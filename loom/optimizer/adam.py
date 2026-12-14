"""AdamW for low-precision model leaves, including FSDP shards."""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw


def adam_state(
    param: Tensor,
    group: dict,
    *,
    master: bool,
    staging: str | torch.device | None = None,
) -> dict[str, Tensor]:
    """Allocate live Adam state or a dormant DCP destination with step -1."""
    device = param.device if staging is None else staging
    step_device = device if group["capturable"] or group["fused"] else "cpu"
    step_dtype = (
        torch.float64
        if not group["fused"] and torch.get_default_dtype() == torch.float64
        else torch.float32
    )
    state = {
        "step": torch.full(
            (), 0 if staging is None else -1, dtype=step_dtype, device=step_device
        )
    }
    if master and param.dtype in (torch.float16, torch.bfloat16):
        param = (
            param.detach().float()
            if staging is None
            else torch.zeros_like(param, device=device, dtype=torch.float32)
        )
        state["master"] = param
    state["exp_avg"] = torch.zeros_like(param, device=device)
    state["exp_avg_sq"] = torch.zeros_like(param, device=device)
    if group["amsgrad"]:
        state["max_exp_avg_sq"] = torch.zeros_like(param, device=device)
    return state


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class MasterAdamW(torch.optim.AdamW):
    """Keep model parameters in the optimizer groups for replicas, FSDP and DCP.

    AdamW updates a private FP32 master on the same mesh as each BF16/FP16
    leaf. Parameters without a gradient keep their previous state untouched.
    """

    @overload
    def step(self, closure: None = None) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["differentiable"]:
                raise ValueError("MasterAdamW does not support differentiable updates")
            active = [p for p in group["params"] if p.grad is not None]
            # Bound the FP32 gradient workspace to one bucket or one large leaf.
            for params in torch._utils._take_tensors(active, 128 << 20):
                self._update(group, params)
        return loss

    def _update(self, group: dict, params: list[Tensor]) -> None:
        states, grads = [], []
        for p in params:
            grad = p.grad
            assert grad is not None
            if grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            if not self.state.get(p):
                self.state[p] = adam_state(p, group, master=True)
            states.append(self.state[p])
            grads.append(_local(grad).to(states[-1]["exp_avg"].dtype))

        # All arithmetic is pointwise on the local shard. Keep DTensors in
        # optimizer.state so DCP can redistribute the master and both moments.
        leaves = [_local(p) for p in params]
        weights = (
            [_local(s["master"]) for s in states] if "master" in states[0] else leaves
        )
        beta1, beta2 = group["betas"]
        adamw(
            weights,
            grads,
            [_local(s["exp_avg"]) for s in states],
            [_local(s["exp_avg_sq"]) for s in states],
            [_local(s["max_exp_avg_sq"]) for s in states] if group["amsgrad"] else [],
            [s["step"] for s in states],
            foreach=group["foreach"],
            capturable=group["capturable"],
            fused=group["fused"],
            grad_scale=getattr(self, "grad_scale", None),
            found_inf=getattr(self, "found_inf", None),
            amsgrad=group["amsgrad"],
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )
        if weights is not leaves:
            torch._foreach_copy_(leaves, weights)

    def load_state_dict(self, state_dict: dict) -> None:
        # Optimizer.load_state_dict casts all tensors except step to the leaf
        # dtype. Give it just the steps for low-precision leaves, then install
        # the untouched FP32 tensors on their destination devices.
        saved = dict(state_dict["state"])
        restored = {}
        for group, source in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            for p, key in zip(group["params"], source["params"], strict=True):
                entry = saved.get(key)
                if not entry or p.dtype not in (torch.float16, torch.bfloat16):
                    continue
                if "master" not in entry:
                    raise ValueError(
                        "Low-precision AdamW checkpoint is missing the FP32 master"
                    )
                saved[key] = {"step": entry["step"]}
                restored[p] = {
                    name: value.to(device=p.device, dtype=torch.float32)
                    for name, value in entry.items()
                    if name != "step"
                }
        super().load_state_dict({**state_dict, "state": saved})
        for p, entry in restored.items():
            self.state[p].update(entry)
