"""AdamW for low-precision model leaves, including FSDP shards."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from typing import Any, overload

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from ..host_memory import local_memory
from ..kernels.rounding import RoundingDraws
from ..numerics import DType
from ._config import AdamWConfig, validate_offload_fraction
from .sharding import OptimizerShard, buckets, gather_weights, local, refresh_weights


def optimizer_state(
    param: Tensor,
    group: dict,
    *,
    master: bool,
    preserved_master: Tensor | None = None,
    staging: str | torch.device | None = None,
    offload_optimizer_state: bool = False,
    moment_dtype: DType | None = None,
) -> dict[str, Tensor]:
    """Allocate per-parameter optimizer state or a DCP destination with step -1."""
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
            if preserved_master is not None:
                param = preserved_master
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


def validate_checkpoint_optimizer(optimizer: torch.optim.Optimizer) -> None:
    # Subclasses can add per-parameter state that our checkpoint templates lack.
    if type(optimizer) not in (torch.optim.AdamW, AdamW):
        raise TypeError(
            "Checkpointing requires torch.optim.AdamW or loom.optimizer.AdamW, "
            f"got {type(optimizer).__qualname__}"
        )


def fresh_optimizer(optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """Copy the update policy without sharing live state or parameter groups."""
    groups = [dict(group) for group in optimizer.param_groups]
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError(f"Cannot clone {type(optimizer).__qualname__}")
    fresh = type(optimizer)(groups)
    if isinstance(optimizer, AdamW) and isinstance(fresh, AdamW):
        # Reuse the original placement even if group settings have changed.
        fresh.shards = optimizer.shards
        fresh.moment_dtype = optimizer.moment_dtype
        fresh._draws = optimizer._draws
        fresh.offload_optimizer_state = optimizer.offload_optimizer_state
        fresh.offloaded = optimizer.offloaded.copy()
        fresh.preserved_masters = optimizer.preserved_masters.copy()
    return fresh


class AdamW(torch.optim.AdamW):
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
        self.moment_dtype = AdamWConfig(moment_dtype=moment_dtype).moment_dtype
        self._draws = {}
        if self.moment_dtype == DType.BF16:
            expert_offsets = expert_offsets or {}
            for group in self.param_groups:
                if group["amsgrad"] or group["maximize"]:
                    raise ValueError("BF16 moments do not support amsgrad or maximize")
                for p in group["params"]:
                    self._draws[p] = _moment_draws(
                        self.state_parameter(p),
                        len(self._draws),
                        expert_offsets.get(p, 0),
                    )
        self.offloaded = self._offload_plan()
        # Packed weights cannot recover their FP32 values after a state reset.
        # Active optimizer state references these same tensors.
        self.preserved_masters: dict[Tensor, Tensor] = {}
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
                item = 4 if master else p.element_size()
                if self.moment_dtype == DType.BF16:
                    item = 2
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

    def preserve_master(self, param: Tensor) -> None:
        """Save the unquantized optimizer shard before packing a compute weight."""
        source = self.state_parameter(param).detach()
        offload = param in self.offloaded
        with local_memory(param.device) if offload else nullcontext():
            self.preserved_masters[param] = torch.empty_like(
                source,
                device="cpu" if offload else source.device,
                pin_memory=offload,
                dtype=torch.float32,
                memory_format=torch.contiguous_format,
            ).copy_(source)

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
                    raise ValueError("AdamW does not support differentiable updates")
                active = [p for p in group["params"] if p.grad is not None]
                # Bound staging to a bucket or one large leaf.
                for replicas, params in self._buckets(group, active):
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

    def _buckets(
        self, group: dict, params: list[Tensor]
    ) -> Iterator[tuple[dist.ProcessGroup | None, list[Tensor]]]:
        return buckets(params, self.shards)

    @torch.no_grad()
    def initialize_device_state(self) -> None:
        """Allocate resident state without advancing the optimizer or its RNG."""
        for group in self.param_groups:
            for p in group["params"]:
                # Offloaded masters move to the host one bucket at a time.
                if p.requires_grad and p not in self.offloaded:
                    self._state_for(p, group)

    def _state_for(self, p: Tensor, group: dict) -> dict[str, Tensor]:
        if not self.state.get(p):
            master = self.preserved_masters.get(p)
            if master is not None and self.discard_after_step:
                master = master.clone()
            self.state[p] = optimizer_state(
                self.state_parameter(p),
                group,
                master=self.needs_master(p),
                preserved_master=master,
                offload_optimizer_state=p in self.offloaded,
                moment_dtype=self.moment_dtype,
            )
        return self.state[p]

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
            states.append(self._state_for(p, group))
            shard = self.shards.get(p) if self.shards else None
            leaves.append(shard.view(p) if shard else local(p))
            grad = shard.view(grad) if shard else local(grad)
            grads.append(grad.to(torch.float32 if self.needs_master(p) else p.dtype))

        # Keep DTensors in optimizer.state for DCP resharding.
        weights = stage("master") if "master" in states[0] else leaves
        steps = [state["step"] for state in states]
        self._step_group(group, params, weights, grads, steps, stage)
        if weights is not leaves:
            refresh_weights(leaves, weights)
        return copies

    def _step_group(
        self,
        group: dict,
        params: list[Tensor],
        weights: list[Tensor],
        grads: list[Tensor],
        steps: list[Tensor],
        stage: Callable[[str], list[Tensor]],
    ) -> None:
        if params[0].is_cuda:
            from ..kernels.adam import adamw as update
        else:
            update = _adamw_cpu
        found_inf = getattr(self, "found_inf", None)
        grad_scale = getattr(self, "grad_scale", None)
        if grad_scale is not None:
            torch._foreach_div_(grads, grad_scale)
        torch._foreach_add_(steps, 1)
        if found_inf is not None:
            torch._foreach_sub_(steps, found_inf)
        update(
            weights,
            grads,
            stage("exp_avg"),
            stage("exp_avg_sq"),
            steps,
            [self._draws.get(p) for p in params],
            self.gradient_multiplier,
            group,
            stage("max_exp_avg_sq") if group["amsgrad"] else None,
            found_inf,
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
                        value = value.to(device=p.device, dtype=dtype)
                    restored[p][name] = value
        super().load_state_dict({**state_dict, "state": saved})
        for p, entry in restored.items():
            if p in self.preserved_masters:
                self.preserved_masters[p] = entry["master"]
            self.state[p].update(entry)


def _moment_draws(
    owner: Tensor, index: int, offset: int
) -> tuple[int, int, tuple[int, ...]]:
    """Shard placement and skipped leaves must not change another element's draws."""
    key = (index + 1) << 32
    # The caller supplies the start of the contiguous EP interval. Add the
    # offsets of FSDP and optimizer shards within that interval.
    if not isinstance(owner, DTensor):
        return key, offset, ()
    size, start = compute_local_shape_and_global_offset(
        owner.shape, owner.device_mesh, owner.placements
    )
    strides = tuple(math.prod(owner.shape[i + 1 :]) for i in range(owner.ndim))
    offset += sum(a * b for a, b in zip(start, strides, strict=True))
    # Leading-axis shards occupy a contiguous interval of Philox counters.
    return key, offset, () if size[1:] == owner.shape[1:] else strides


def _adamw_cpu(
    weights: list[Tensor],
    grads: list[Tensor],
    ms: list[Tensor],
    vs: list[Tensor],
    steps: list[Tensor],
    draws: list[tuple[int, int, tuple[int, ...]] | None],
    scale: float | Tensor | None,
    group: dict,
    maxima: list[Tensor] | None,
    found_inf: Tensor | None,
) -> None:
    if found_inf is not None and found_inf.item():
        return
    b1, b2 = group["betas"]
    lr, eps = group["lr"], group["eps"]
    decay = 1 - lr * group["weight_decay"]
    for i, master in enumerate(weights):
        if not master.numel():
            continue
        g = grads[i] if scale is None else grads[i] * scale
        if group["maximize"]:
            g = -g
        # FP32 moments update in place. BF16 stores round after the master update.
        avg = ms[i].to(master.dtype).lerp_(g, 1 - b1)
        sq = vs[i].to(master.dtype).mul_(b2).addcmul_(g, g, value=1 - b2)
        denom = sq
        if maxima is not None:
            denom = torch.maximum(maxima[i], sq, out=maxima[i])
        t = int(steps[i].item())
        denom = denom.sqrt().div_(math.sqrt(1 - b2**t)).add_(eps)
        master.mul_(decay).addcdiv_(avg, denom, value=-lr / (1 - b1**t))
        if (draw := draws[i]) is not None:
            _store_bf16_moments(ms[i], vs[i], avg, sq, steps[i], draw)


def _store_bf16_moments(
    m: Tensor,
    v: Tensor,
    avg: Tensor,
    sq: Tensor,
    step: Tensor,
    draws: tuple[int, int, tuple[int, ...]],
) -> None:
    key, offset, strides = draws
    rng = RoundingDraws(step, key)
    if strides:
        # Column shards skip the counters belonging to the other ranks.
        span = 1 + sum((s - 1) * k for s, k in zip(m.shape, strides, strict=True))
        words = rng.words((span,), offset=offset)
        noise = words.as_strided(m.shape, strides)
    else:
        noise = rng.words(m.shape, offset=offset)
    for out, value, bits in ((m, avg, noise & 0xFFFF), (v, sq, noise >> 16)):
        raw = value.view(torch.int32)
        rounded = (raw >> 16) + (bits < (raw & 0xFFFF))
        rounded.masked_fill_(value.isnan(), 0x7FFF)
        out.copy_(rounded.to(torch.int16).view(torch.bfloat16))
