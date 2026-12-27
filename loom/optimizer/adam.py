"""AdamW for low-precision model leaves, including FSDP shards."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, overload

import torch
from torch import Tensor
from torch.optim.adamw import adamw

from ..host_memory import local_memory
from ..kernels.adam import adamw_bf16_moments, moment_draws
from ..numerics import DType
from ._config import validate_offload_fraction
from .muon import muon_buckets, muon_update
from .sharding import OptimizerShard, buckets, gather_weights, local, refresh_weights


def adam_state(
    param: Tensor,
    group: dict,
    *,
    master: bool,
    initial_master: Tensor | None = None,
    staging: str | torch.device | None = None,
    offload_optimizer_state: bool = False,
    moment_dtype: DType = DType.FP32,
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
    names = ["momentum_buffer"] if group.get("muon") else ["exp_avg", "exp_avg_sq"]
    if not group.get("muon") and group["amsgrad"]:
        names.append("max_exp_avg_sq")
    with local_memory(param_device) if offload else nullcontext():
        if master:
            if initial_master is not None:
                param = initial_master
            elif staging is None:
                # Initialize from the GPU leaf. The first update can use this
                # copy directly and send only the updated master to the host.
                param = param.detach().to(torch.float32, copy=True)
            else:
                param = torch.zeros_like(
                    param,
                    device=device,
                    dtype=torch.float32,
                    pin_memory=offload and torch.device(device).type == "cpu",
                )
            state["master"] = param
        dtype = torch.bfloat16 if moment_dtype == DType.BF16 else param.dtype
        for name in names:
            state[name] = torch.zeros_like(
                param,
                device="cpu" if offload else device,
                dtype=dtype,
                pin_memory=offload,
            )
    return state


def fresh_optimizer[T: torch.optim.Adam](optimizer: T) -> T:
    """Copy the update policy without sharing live state or parameter groups."""
    groups = [dict(group) for group in optimizer.param_groups]
    fresh = type(optimizer)(groups)
    if isinstance(optimizer, MasterAdamW) and isinstance(fresh, MasterAdamW):
        # Reuse the original placement even if group settings have changed.
        fresh.shards = optimizer.shards
        fresh.moment_dtype = optimizer.moment_dtype
        fresh._draws = optimizer._draws
        fresh.offload_optimizer_state = optimizer.offload_optimizer_state
        fresh.offloaded = optimizer.offloaded.copy()
        fresh.initial_masters = optimizer.initial_masters.copy()
    return fresh


class MasterAdamW(torch.optim.AdamW):
    """Keep model parameters in the optimizer groups for replicas, FSDP and DCP.

    AdamW keeps FP32 masters for low-precision weights. Replicas
    own disjoint slices of the master and moments. Offloaded state lives
    in pinned host memory between updates. BF16 moment storage is opt-in.
    AdamW math and gradient scaling stay in FP32. Philox draws are indexed by
    parameter order, update count and logical element, independent of buckets.
    Parameters without a gradient keep their previous state untouched.
    As with torch.optim, direct step() calls expect synchronized gradients.
    Loom's trainer reduces and clips the owned slices before calling step().
    """

    def __init__(
        self,
        *args: Any,
        offload_optimizer_state: float = 0.0,
        moment_dtype: DType = DType.FP32,
        expert_offsets: dict[Tensor, int] | None = None,
        shards: dict[Tensor, OptimizerShard] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.offload_optimizer_state = validate_offload_fraction(
            offload_optimizer_state
        )
        # Full fine-tuning supplies a layout even when there are no replicas.
        # Adapter optimizers keep their existing moment-only offload policy.
        self.shards = shards
        self.moment_dtype = DType(moment_dtype)
        if self.moment_dtype not in (DType.FP32, DType.BF16):
            raise ValueError("AdamW moments must be fp32 or bf16")
        self._draws = {}
        if self.moment_dtype == DType.BF16:
            expert_offsets = expert_offsets or {}
            for group in self.param_groups:
                if group["amsgrad"] or group["maximize"]:
                    raise ValueError("BF16 moments do not support amsgrad or maximize")
                for p in group["params"]:
                    self._draws[p] = moment_draws(
                        self.state_parameter(p),
                        len(self._draws),
                        expert_offsets.get(p, 0),
                    )
        self.offloaded = self._offload_plan()
        # A packed compute leaf cannot reconstruct its pre-quantization value.
        # Transfer ownership to the live state on the first step with a gradient.
        self.initial_masters: dict[Tensor, Tensor] = {}
        self.discard_after_step = False
        self.gradient_multiplier: float | Tensor | None = None
        self._writeback: torch.cuda.Stream | None = None

    @property
    def offload_master(self) -> bool:
        return self.shards is not None

    @staticmethod
    def needs_master(param: Tensor) -> bool:
        return param.dtype in (torch.float16, torch.bfloat16)

    def _offload_plan(self) -> set[Tensor]:
        """Take whole local states in parameter order, independent of first use."""
        if not self.offload_optimizer_state:
            return set()
        sizes = {}
        for group in self.param_groups:
            for p in group["params"]:
                if not p.is_cuda:
                    continue
                shard = self.shards.get(p) if self.shards else None
                weight = shard.view(p) if shard else local(p)
                master = self.needs_master(p)
                moments = 1 if group.get("muon") else 2 + int(group["amsgrad"])
                item = (
                    2
                    if self.moment_dtype == DType.BF16
                    else (4 if master else p.element_size())
                )
                sizes[p] = weight.numel() * (
                    moments * item + 4 * int(self.offload_master and master)
                )
        remaining = self.offload_optimizer_state * sum(sizes.values())
        selected = set()
        for p, nbytes in sizes.items():
            if remaining <= 0:
                break
            selected.add(p)
            remaining -= nbytes
        return selected

    def state_parameter(self, param: Tensor) -> Tensor:
        """A zero-copy view with the layout of the master and moments."""
        shard = self.shards.get(param) if self.shards else None
        return shard.parameter(param) if shard else param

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
                batch = muon_buckets if group.get("muon") else buckets
                for replicas, params in batch(active, self.shards):
                    copies = self._update(group, params)
                    if self.discard_after_step:
                        # A one-step warmup only needs one bucket of moments.
                        for p in params:
                            del self.state[p]
                    if replicas is not None:
                        assert self.shards is not None
                        gather_weights(params, self.shards, replicas)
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
                return [local(s[name]) for s in states]
            staged = []
            # Placement may differ even inside a collective bucket. Never
            # change bucket boundaries based on a rank's local byte budget.
            for p, state in zip(params, states, strict=True):
                value = state[name]
                if p not in self.offloaded:
                    staged.append(local(value))
                    continue
                if value.is_cuda:
                    # A master's first update starts on GPU. Other leaves
                    # in this bucket may already have pinned state.
                    gpu = local(value)
                    with local_memory(device):
                        value = state[name] = torch.empty_like(
                            value, device="cpu", pin_memory=True
                        )
                else:
                    gpu = local(value).to(device, non_blocking=True)
                copies.append((local(value), gpu))
                staged.append(gpu)
            return staged

        states, grads, leaves = [], [], []
        for p in params:
            grad = p.grad
            assert grad is not None
            if grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            if not self.state.get(p):
                initial = self.initial_masters.pop(p, None)
                if initial is not None and self.discard_after_step:
                    initial = initial.clone()
                self.state[p] = adam_state(
                    self.state_parameter(p),
                    group,
                    master=self.needs_master(p),
                    initial_master=initial,
                    offload_optimizer_state=p in self.offloaded,
                    moment_dtype=self.moment_dtype,
                )
            states.append(self.state[p])
            shard = self.shards.get(p) if self.shards else None
            leaves.append(shard.view(p) if shard else local(p))
            grad = shard.view(grad) if shard else local(grad)
            grads.append(grad.to(torch.float32 if self.needs_master(p) else p.dtype))

        # Keep DTensors in optimizer.state for DCP resharding.
        weights = stage("master") if "master" in states[0] else leaves
        if group.get("muon"):
            if self.gradient_multiplier is not None:
                torch._foreach_mul_(grads, self.gradient_multiplier)
            muon_update(
                params,
                weights,
                grads,
                stage("momentum_buffer"),
                self.shards,
                gate_up=group["muon"] == "gate_up",
                lr=group["lr"],
                weight_decay=group["weight_decay"],
            )
            torch._foreach_add_([s["step"] for s in states], 1)
        elif self.moment_dtype == DType.BF16:
            steps = [s["step"] for s in states]
            torch._foreach_add_(steps, 1)
            for p, weight, grad, m, v, step in zip(
                params,
                weights,
                grads,
                stage("exp_avg"),
                stage("exp_avg_sq"),
                steps,
                strict=True,
            ):
                adamw_bf16_moments(
                    weight,
                    grad,
                    m,
                    v,
                    step,
                    self._draws[p],
                    self.gradient_multiplier,
                    lr=group["lr"],
                    betas=group["betas"],
                    eps=group["eps"],
                    weight_decay=group["weight_decay"],
                )
        else:
            # Splitting a projection inside an expert bank can leave gaps between
            # experts. Fused AdamW requires dense weights, gradients and moments.
            if group["fused"] and self.shards:
                for i, state in enumerate(states):
                    moment = local(state["exp_avg"])
                    if weights[i].stride() != moment.stride():
                        if weights is leaves:
                            weights = leaves.copy()
                        weights[i] = torch.empty_like(moment, device=device).copy_(
                            weights[i]
                        )
                    if grads[i].stride() != moment.stride():
                        grads[i] = torch.empty_like(moment, device=device).copy_(
                            grads[i]
                        )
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
            refresh_weights(leaves, weights)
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
            if group.get("muon") != source.get("muon"):
                raise ValueError("Incompatible Muon and AdamW checkpoint groups")
            for p, key in zip(group["params"], source["params"], strict=True):
                entry = saved.get(key)
                master = self.needs_master(p)
                offload = p in self.offloaded
                if not entry or not (
                    offload or master or self.moment_dtype == DType.BF16
                ):
                    continue
                if master and "master" not in entry:
                    raise ValueError("AdamW checkpoint is missing the FP32 master")
                saved[key] = {"step": entry["step"]}
                restored[p] = {}
                for name, value in entry.items():
                    if name == "step":
                        continue
                    # Checkpoints store the values. The destination chooses their precision.
                    dtype = (
                        torch.float32
                        if name == "master"
                        else self.moment_dtype.as_torch()
                    )
                    if offload and (name != "master" or self.offload_master):
                        if value.dtype != dtype or not local(value).is_pinned():
                            with local_memory(p.device):
                                value = torch.empty_like(
                                    value, device="cpu", dtype=dtype, pin_memory=True
                                ).copy_(value)
                    else:
                        value = value.to(
                            device=p.device,
                            dtype=dtype,
                        )
                    restored[p][name] = value
        super().load_state_dict({**state_dict, "state": saved})
        for p, entry in restored.items():
            self.initial_masters.pop(p, None)
            self.state[p].update(entry)
