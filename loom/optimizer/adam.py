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
from ._config import validate_offload_fraction


def adam_state(
    param: Tensor,
    group: dict,
    *,
    master: bool,
    staging: str | torch.device | None = None,
    offload_optimizer_state: bool = False,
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
    names = ["exp_avg", "exp_avg_sq"]
    if group["amsgrad"]:
        names.append("max_exp_avg_sq")
    with local_memory(param_device) if offload else nullcontext():
        if master and param.dtype in (torch.float16, torch.bfloat16):
            if staging is None:
                # Initialize from the GPU leaf. The first update can use this
                # copy directly and send only the updated master to the host.
                param = param.detach().float()
            else:
                param = torch.zeros_like(
                    param,
                    device=device,
                    dtype=torch.float32,
                    pin_memory=offload and torch.device(device).type == "cpu",
                )
            state["master"] = param
        for name in names:
            state[name] = (
                torch.zeros_like(param, device="cpu", pin_memory=True)
                if offload
                else torch.zeros_like(param, device=device)
            )
    return state


def fresh_optimizer[T: torch.optim.Adam](optimizer: T) -> T:
    """Copy the update policy without sharing live state or parameter groups."""
    groups = [dict(group) for group in optimizer.param_groups]
    fresh = type(optimizer)(groups)
    if isinstance(optimizer, MasterAdamW) and isinstance(fresh, MasterAdamW):
        # Reuse the original placement even if group settings have changed.
        fresh.full_fine_tuning = optimizer.full_fine_tuning
        fresh.offload_optimizer_state = optimizer.offload_optimizer_state
        fresh.offloaded = optimizer.offloaded.copy()
    return fresh


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class MasterAdamW(torch.optim.AdamW):
    """Keep model parameters in the optimizer groups for replicas, FSDP and DCP.

    AdamW updates a private FP32 master on the same mesh as each BF16/FP16
    leaf. Offloaded state lives in pinned host memory between updates.
    Parameters without a gradient keep their previous state untouched.
    """

    def __init__(
        self,
        *args: Any,
        offload_optimizer_state: float = 0.0,
        full_fine_tuning: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.offload_optimizer_state = validate_offload_fraction(
            offload_optimizer_state
        )
        self.full_fine_tuning = full_fine_tuning
        self.offloaded = self._offload_plan()
        self.gradient_multiplier: float | Tensor | None = None
        self._writeback: torch.cuda.Stream | None = None

    @property
    def offload_master(self) -> bool:
        return self.full_fine_tuning

    def _offload_plan(self) -> set[Tensor]:
        """Take whole local states in parameter order, independent of first use."""
        if not self.offload_optimizer_state:
            return set()
        sizes = {}
        for group in self.param_groups:
            for p in group["params"]:
                if not p.is_cuda:
                    continue
                weight = _local(p)
                low_precision = p.dtype in (torch.float16, torch.bfloat16)
                moments = 3 if group["amsgrad"] else 2
                # Native FP32 weights already serve as their own master.
                copies = moments + int(self.offload_master and low_precision)
                sizes[p] = (
                    weight.numel() * (4 if low_precision else p.element_size()) * copies
                )
        remaining = self.offload_optimizer_state * sum(sizes.values())
        selected = set()
        for p, nbytes in sizes.items():
            if remaining <= 0:
                break
            selected.add(p)
            remaining -= nbytes
        return selected

    def synchronize_offload(self) -> None:
        """Wait for pending writes before reading pinned state on the CPU."""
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
        try:
            for group in self.param_groups:
                if group["differentiable"]:
                    raise ValueError(
                        "MasterAdamW does not support differentiable updates"
                    )
                active = [p for p in group["params"] if p.grad is not None]
                # Bound staging to a bucket or one large leaf.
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
            self.gradient_multiplier = None
            if pending:
                assert self._writeback is not None
                torch.cuda.current_stream(self._writeback.device).wait_stream(
                    self._writeback
                )
        return loss

    def _update(self, group: dict, params: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
        copies: list[tuple[Tensor, Tensor]] = []
        device = params[0].device

        def stage(name: str) -> list[Tensor]:
            if not self.offloaded or (name == "master" and not self.offload_master):
                return [_local(s[name]) for s in states]
            staged = []
            # A bucket can contain both GPU and offloaded state.
            for p, state in zip(params, states, strict=True):
                value = state[name]
                if p not in self.offloaded:
                    staged.append(_local(value))
                    continue
                if value.is_cuda:
                    # A master's first update starts on GPU. Other leaves
                    # in this bucket may already have pinned state.
                    gpu = _local(value)
                    with local_memory(device):
                        value = state[name] = torch.empty_like(
                            value, device="cpu", pin_memory=True
                        )
                else:
                    gpu = _local(value).to(device, non_blocking=True)
                copies.append((_local(value), gpu))
                staged.append(gpu)
            return staged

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
                    offload_optimizer_state=p in self.offloaded,
                )
            states.append(self.state[p])
            grads.append(_local(grad).to(states[-1]["exp_avg"].dtype))

        # All arithmetic is pointwise on the local shard. Keep DTensors in
        # optimizer.state so DCP can redistribute the master and both moments.
        leaves = [_local(p) for p in params]
        weights = stage("master") if "master" in states[0] else leaves
        beta1, beta2 = group["betas"]
        if self.gradient_multiplier is not None:
            torch._foreach_mul_(grads, self.gradient_multiplier)
        adamw(
            weights,
            grads,
            stage("exp_avg"),
            stage("exp_avg_sq"),
            stage("max_exp_avg_sq") if group["amsgrad"] else [],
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
                offload = p in self.offloaded
                if not entry or not (offload or low_precision):
                    continue
                if low_precision and "master" not in entry:
                    raise ValueError(
                        "Low-precision AdamW checkpoint is missing the FP32 master"
                    )
                saved[key] = {"step": entry["step"]}
                restored[p] = {}
                for name, value in entry.items():
                    if name == "step":
                        continue
                    if offload and (name != "master" or self.offload_master):
                        if not _local(value).is_pinned():
                            with local_memory(p.device):
                                value = torch.empty_like(
                                    value, device="cpu", pin_memory=True
                                ).copy_(value)
                    else:
                        value = value.to(
                            device=p.device,
                            dtype=torch.float32 if low_precision else p.dtype,
                        )
                    restored[p][name] = value
        super().load_state_dict({**state_dict, "state": saved})
        for p, entry in restored.items():
            self.state[p].update(entry)
