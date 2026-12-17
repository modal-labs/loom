"""AdamW for low-precision model leaves, including FSDP shards."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, overload

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw

from ..host_memory import local_memory


def adam_state(
    param: Tensor,
    group: dict,
    *,
    master: bool,
    staging: str | torch.device | None = None,
    offload_optimizer_state: bool = False,
    offload_master_weights: bool = False,
    bf16_moments: bool = False,
) -> dict[str, Tensor]:
    """Allocate live Adam state or a dormant DCP destination with step -1."""
    offload = offload_optimizer_state and param.is_cuda
    param_device = param.device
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
    dtype = None
    if master and param.dtype in (torch.float16, torch.bfloat16):
        if offload and offload_master_weights:
            with local_memory(param_device):
                host = torch.zeros_like(
                    param.detach(), device="cpu", dtype=torch.float32, pin_memory=True
                )
            if staging is None:
                _local(host).copy_(_local(param.detach()))
            param = host
        else:
            param = (
                param.detach().float()
                if staging is None
                else torch.zeros_like(param, device=device, dtype=torch.float32)
            )
        state["master"] = param
        dtype = torch.bfloat16 if bf16_moments else None
    names = ["exp_avg", "exp_avg_sq"]
    if group["amsgrad"]:
        names.append("max_exp_avg_sq")
    with local_memory(param_device) if offload else nullcontext():
        for name in names:
            state[name] = (
                torch.zeros_like(param, device="cpu", dtype=dtype, pin_memory=True)
                if offload
                else torch.zeros_like(param, device=device, dtype=dtype)
            )
    return state


def fresh_optimizer[T: torch.optim.Adam](optimizer: T) -> T:
    """Copy the update policy without sharing live state or parameter groups."""
    groups = [dict(group) for group in optimizer.param_groups]
    kwargs: dict[str, Any] = {}
    if isinstance(optimizer, MasterAdamW):
        kwargs["offload_optimizer_state"] = optimizer.offload_optimizer_state
        kwargs["offload_master_weights"] = optimizer.offload_master_weights
        kwargs["bf16_moments"] = optimizer.bf16_moments
    return type(optimizer)(groups, **kwargs)


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class MasterAdamW(torch.optim.AdamW):
    """Keep model parameters in the optimizer groups for replicas, FSDP and DCP.

    AdamW updates a private FP32 master on the same mesh as each BF16/FP16
    leaf. Offloaded moments, and optionally the master, live in pinned host
    memory between updates.
    BF16 moments of those leaves are rounded stochastically on CUDA.
    Parameters without a gradient keep their previous state untouched.
    """

    def __init__(
        self,
        *args: Any,
        offload_optimizer_state: bool = False,
        offload_master_weights: bool = False,
        bf16_moments: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if offload_master_weights and not offload_optimizer_state:
            raise ValueError("offload_master_weights needs offload_optimizer_state")
        self.offload_optimizer_state = offload_optimizer_state
        self.offload_master_weights = offload_master_weights
        self.bf16_moments = bf16_moments
        self._writeback: torch.cuda.Stream | None = None

    def synchronize_offload(self) -> None:
        """Wait for pending writes before reading pinned moments on the CPU."""
        if self._writeback is not None:
            self._writeback.synchronize()

    def state_dict(self) -> dict:
        self.synchronize_offload()
        return super().state_dict()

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
        pending: list[tuple[Tensor, Tensor]] = []
        self._drawn = 0
        try:
            for group in self.param_groups:
                if group["differentiable"]:
                    raise ValueError(
                        "MasterAdamW does not support differentiable updates"
                    )
                active = [p for p in group["params"] if p.grad is not None]
                # Bound gradient and moment staging to a bucket or one large leaf.
                for params in torch._utils._take_tensors(active, 128 << 20):
                    copies = self._update(group, params)
                    if not copies:
                        continue
                    device = params[0].device
                    if self._writeback is None:
                        self._writeback = torch.cuda.Stream(device=device)
                    current = torch.cuda.current_stream(device)
                    # First upload and update bucket i while i-1 goes back to
                    # the host. Fence i-1 before reusing its staging storage.
                    current.wait_stream(self._writeback)
                    pending = copies
                    self._writeback.wait_stream(current)
                    with torch.cuda.stream(self._writeback):
                        for host, gpu in pending:
                            host.copy_(gpu, non_blocking=True)
        finally:
            if pending:
                assert self._writeback is not None
                torch.cuda.current_stream(self._writeback.device).wait_stream(
                    self._writeback
                )
        return loss

    def _update(self, group: dict, params: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
        copies: list[tuple[Tensor, Tensor]] = []
        device = params[0].device
        offload = self.offload_optimizer_state and params[0].is_cuda

        def staged(name: str) -> list[Tensor]:
            values = [_local(s[name]) for s in states]
            if not offload or values[0].is_cuda:
                return values
            gpu = [v.to(device, non_blocking=True) for v in values]
            copies.extend(zip(values, gpu, strict=True))
            return gpu

        states, grads = [], []
        for p in params:
            grad = p.grad
            assert grad is not None
            if grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            if not self.state.get(p):
                self.state[p] = adam_state(
                    p,
                    group,
                    master=True,
                    offload_optimizer_state=offload,
                    offload_master_weights=self.offload_master_weights,
                    bf16_moments=self.bf16_moments,
                )
            states.append(self.state[p])
            grads.append(_local(grad).to(states[-1]["exp_avg"].dtype))

        # All arithmetic is pointwise on the local shard. Keep DTensors in
        # optimizer.state so DCP can redistribute the master and both moments.
        leaves = [_local(p) for p in params]
        weights = staged("master") if "master" in states[0] else leaves
        if weights is not leaves and states[0]["exp_avg"].dtype == torch.bfloat16:
            self._update_rounded(
                group, weights, grads, staged("exp_avg"), staged("exp_avg_sq"), states
            )
            torch._foreach_copy_(leaves, weights)
            return copies
        beta1, beta2 = group["betas"]
        adamw(
            weights,
            grads,
            staged("exp_avg"),
            staged("exp_avg_sq"),
            staged("max_exp_avg_sq") if group["amsgrad"] else [],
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
        return copies

    def _update_rounded(
        self,
        group: dict,
        weights: list[Tensor],
        grads: list[Tensor],
        exp_avgs: list[Tensor],
        exp_avg_sqs: list[Tensor],
        states: list[dict[str, Tensor]],
    ) -> None:
        from ..kernels.adam import adamw_bf16_moments

        if group["amsgrad"] or group["maximize"] or not weights[0].is_cuda:
            raise ValueError("BF16 moments need CUDA, without amsgrad or maximize")
        steps = [s["step"] for s in states]
        torch._foreach_add_(steps, 1)
        for weight, grad, exp_avg, exp_avg_sq, step in zip(
            weights,
            grads,
            exp_avgs,
            exp_avg_sqs,
            torch.stack(steps).tolist(),
            strict=True,
        ):
            # The update count and position in this step fix every draw.
            self._drawn += adamw_bf16_moments(
                weight,
                grad,
                exp_avg,
                exp_avg_sq,
                lr=float(group["lr"]),
                betas=group["betas"],
                eps=group["eps"],
                weight_decay=group["weight_decay"],
                step=int(step),
                first_block=self._drawn,
            )

    def load_state_dict(self, state_dict: dict) -> None:
        self.synchronize_offload()
        # Optimizer.load_state_dict casts all tensors except step to the leaf
        # dtype and device. Restore the steps there, then install masters and
        # moments separately so checkpoint residency never controls a new run.
        saved = dict(state_dict["state"])
        restored = {}
        for group, source in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            for p, key in zip(group["params"], source["params"], strict=True):
                entry = saved.get(key)
                low_precision = p.dtype in (torch.float16, torch.bfloat16)
                offload = self.offload_optimizer_state and p.is_cuda
                if not entry or not (offload or low_precision):
                    continue
                if low_precision and "master" not in entry:
                    raise ValueError(
                        "Low-precision AdamW checkpoint is missing the FP32 master"
                    )
                saved[key] = {"step": entry["step"]}
                restored[p] = {}
                dtype = torch.float32 if low_precision else p.dtype
                # The optimizer's setting, not the checkpoint's, picks the moment format.
                moment = (
                    torch.bfloat16 if low_precision and self.bf16_moments else dtype
                )
                for name, value in entry.items():
                    if name == "step":
                        continue
                    want = dtype if name == "master" else moment
                    if offload and (name != "master" or self.offload_master_weights):
                        if not _local(value).is_pinned() or value.dtype != want:
                            with local_memory(p.device):
                                value = torch.empty_like(
                                    value, device="cpu", dtype=want, pin_memory=True
                                ).copy_(value)
                    else:
                        value = value.to(device=p.device, dtype=want)
                    restored[p][name] = value
        super().load_state_dict({**state_dict, "state": saved})
        for p, entry in restored.items():
            self.state[p].update(entry)
