"""AdamW updates with optional stochastically rounded BF16 moments."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.optim.optimizer import ParamsT

from ..kernels.rounding import RoundingDraws
from ..numerics import DType
from ._config import AdamWConfig
from .base import Optimizer, optimizer_state
from .sharding import OptimizerShard


def validate_checkpoint_optimizer(optimizer: torch.optim.Optimizer) -> None:
    # Subclasses can add per-parameter state that our checkpoint templates lack.
    if type(optimizer) not in (torch.optim.AdamW, AdamW):
        raise TypeError(
            "Checkpointing requires torch.optim.AdamW or loom.optimizer.AdamW, "
            f"got {type(optimizer).__qualname__}"
        )


def adamw_defaults(
    lr: float | Tensor = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    amsgrad: bool = False,
    *,
    maximize: bool = False,
    foreach: bool | None = None,
    capturable: bool = False,
    differentiable: bool = False,
    fused: bool | None = None,
) -> dict[str, Any]:
    """Keep AdamW parameter groups compatible with PyTorch checkpoints."""
    if not (lr >= 0 and eps >= 0 and weight_decay >= 0):
        raise ValueError("lr, eps and weight_decay must be nonnegative")
    if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
        raise ValueError("AdamW requires two betas in [0, 1)")
    if fused and (foreach or differentiable):
        raise ValueError("fused AdamW does not support foreach or differentiable")
    return dict(
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        amsgrad=amsgrad,
        maximize=maximize,
        foreach=foreach,
        capturable=capturable,
        differentiable=differentiable,
        fused=fused,
        decoupled_weight_decay=True,
    )


class AdamW(Optimizer):
    """AdamW with FP32 updates and optional BF16 moment storage.

    Philox draws depend on parameter order, update count and logical element,
    independent of bucket boundaries.
    """

    def __init__(
        self,
        params: ParamsT,
        *args: Any,
        moment_dtype: DType = DType.FP32,
        expert_offsets: dict[Tensor, int] | None = None,
        offload_optimizer_state: float = 0.0,
        shards: dict[Tensor, OptimizerShard] | None = None,
        **kwargs: Any,
    ) -> None:
        dtype = AdamWConfig(moment_dtype=moment_dtype).moment_dtype
        defaults = adamw_defaults(*args, **kwargs)
        super().__init__(
            params,
            defaults,
            moment_dtype=dtype,
            offload_optimizer_state=offload_optimizer_state,
            shards=shards,
        )
        if defaults["fused"]:
            self._step_supports_amp_scaling = True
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

    def _step_resident(self, group: dict, params: list[Tensor]) -> bool:
        # Resident FP32 adapters can use ATen's multi-tensor kernel directly.
        # This avoids building buckets and a GPU pointer table in Python.
        if (
            self.shards is not None
            or self.offloaded
            or self.discard_after_step
            or self.gradient_multiplier is not None
            or self.moment_dtype != DType.FP32
            or not group["fused"]
            or group["amsgrad"]
            or getattr(self, "found_inf", None) is not None
            or getattr(self, "grad_scale", None) is not None
        ):
            return False
        device = params[0].device
        if device.type != "cuda":
            return False
        grads = []
        for p in params:
            g = p.grad
            assert g is not None
            if (
                isinstance(p, DTensor)
                or p.device != device
                or p.dtype != torch.float32
                or g.dtype != torch.float32
                or not p.is_contiguous()
                or not g.is_contiguous()
            ):
                return False
            grads.append(g)
        states = []
        for p in params:
            if not (state := self.state.get(p)):
                self.state[p] = state = optimizer_state(p, group, master=False)
            states.append(state)
        steps = [s["step"] for s in states]
        torch._foreach_add_(steps, 1)
        torch._fused_adamw_(
            params,
            grads,
            [s["exp_avg"] for s in states],
            [s["exp_avg_sq"] for s in states],
            [],
            steps,
            amsgrad=False,
            lr=group["lr"],
            beta1=group["betas"][0],
            beta2=group["betas"][1],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )
        return True

    def _step_group(
        self,
        group: dict,
        params: list[Tensor],
        weights: list[Tensor],
        grads: list[Tensor],
        steps: list[Tensor],
        stage: Callable[[str], list[Tensor]],
    ) -> None:
        step_adamw(self, group, params, weights, grads, steps, stage)


def step_adamw(
    optimizer: Optimizer,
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
    found_inf = getattr(optimizer, "found_inf", None)
    grad_scale = getattr(optimizer, "grad_scale", None)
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
        [optimizer._draws.get(p) for p in params],
        optimizer.gradient_multiplier,
        group,
        stage("max_exp_avg_sq") if group["amsgrad"] else None,
        found_inf,
    )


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
