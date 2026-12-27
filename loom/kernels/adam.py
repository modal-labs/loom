"""FP32 AdamW with stateless stochastic rounding on the two BF16 stores."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from .rounding import PHILOX_ROUNDS, RoundingDraws

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


class MomentDraws(NamedTuple):
    key: int
    offset: int
    strides: tuple[int, ...]


def moment_draws(owner: Tensor, index: int, offset: int) -> MomentDraws:
    """Shard placement and skipped leaves must not change another element's draws."""
    key = (index + 1) << 32
    # The caller supplies the start of the contiguous EP interval. Add the
    # offsets of FSDP and optimizer shards within that interval.
    if not isinstance(owner, DTensor):
        return MomentDraws(key, offset, ())
    size, start = compute_local_shape_and_global_offset(
        owner.shape, owner.device_mesh, owner.placements
    )
    strides = tuple(math.prod(owner.shape[i + 1 :]) for i in range(owner.ndim))
    offset += sum(a * b for a, b in zip(start, strides, strict=True))
    # Leading-axis shards occupy a contiguous interval of Philox counters.
    return MomentDraws(key, offset, () if size[1:] == owner.shape[1:] else strides)


if triton is not None:
    _ROUNDS = tl.constexpr(PHILOX_ROUNDS)

    @triton.jit
    def _offsets(index: tl.tensor, shape: tl.tuple, strides: tl.tuple) -> tl.tensor:
        offset = tl.full(index.shape, 0, tl.int64)
        for i in tl.static_range(len(strides) - 1, 0, -1):
            offset += (index % shape[i]) * strides[i]
            index //= shape[i]
        return offset + index * strides[0]

    @triton.jit
    def _round_bf16(x: tl.tensor, noise: tl.tensor) -> tl.tensor:
        bits = x.to(tl.uint32, bitcast=True)
        rounded = (bits >> 16) + (noise < (bits & 0xFFFF))
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
        return rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)

    # Preserve n alignment so the tail mask allows vectorized loads and stores.
    @triton.jit(do_not_specialize=["key", "offset"])
    def _adamw(
        Master: tl.tensor,
        Grad: tl.tensor,
        M: tl.tensor,
        V: tl.tensor,
        Step: tl.tensor,
        Scale: tl.tensor,
        scale: tl.float32,
        n: tl.int64,
        key: tl.int64,
        offset: tl.int64,
        shape: tl.tuple,
        strides: tl.tuple,
        grad_strides: tl.tuple,
        master_strides: tl.tuple,
        moment_strides: tl.tuple,
        decay: tl.float32,
        lerp: tl.float32,
        beta2: tl.float32,
        square: tl.float32,
        log_b1: tl.float32,
        log_b2: tl.float32,
        eps: tl.float32,
        lr: tl.float32,
        ALIGNED: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        start = tl.program_id(0).to(tl.int64) * BLOCK
        i = start + tl.arange(0, BLOCK)
        valid = i < n
        step = tl.load(Step).to(tl.float32)
        seed = key.to(tl.uint64) | step.to(tl.uint64)
        if ALIGNED:
            # One Philox block supplies both moments of four weights.
            block = (offset + start) // 4 + tl.arange(0, BLOCK // 4)
            a, b, c, d = tl.randint4x(seed, block.to(tl.uint64), n_rounds=_ROUNDS)
            noise = tl.join(tl.join(a, c), tl.join(b, d)).reshape(BLOCK)
        else:
            # Uneven and column shards can begin in the middle of a block.
            pos = offset + _offsets(i, shape, strides)
            a, b, c, d = tl.randint4x(seed, (pos // 4).to(tl.uint64), n_rounds=_ROUNDS)
            noise = tl.where(
                pos & 2 != 0, tl.where(pos & 1 != 0, d, c), tl.where(pos & 1 != 0, b, a)
            )
        wi = _offsets(i, shape, master_strides)
        mi = _offsets(i, shape, moment_strides)
        gi = _offsets(i, shape, grad_strides)
        g = tl.load(Grad + gi, valid, 0.0).to(tl.float32)
        if Scale is not None:
            g *= tl.load(Scale).to(tl.float32)
        else:
            g *= scale
        m = tl.load(M + mi, valid, 0.0).to(tl.float32)
        v = tl.load(V + mi, valid, 0.0).to(tl.float32)
        w = tl.load(Master + wi, valid, 0.0)
        m += lerp * (g - m)
        v = beta2 * v + square * g * g
        # Keep the step counter on device, including inside offloaded buckets.
        step_size = lr / -libdevice.expm1(step * log_b1)
        correction = 1.0 / tl.sqrt(-libdevice.expm1(step * log_b2))
        w = w * decay - step_size * m / (tl.sqrt(v) * correction + eps)
        tl.store(Master + wi, w, valid)
        tl.store(M + mi, _round_bf16(m, noise & 0xFFFF), valid)
        tl.store(V + mi, _round_bf16(v, noise >> 16), valid)


def adamw_bf16_moments(
    master: Tensor,
    grad: Tensor,
    m: Tensor,
    v: Tensor,
    step: Tensor,
    draws: MomentDraws,
    scale: float | Tensor | None,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    """Apply the unrounded FP32 update before storing the next moments."""
    n = master.numel()
    if not n:
        return
    b1, b2 = betas
    if not master.is_cuda:
        g = grad.float()
        if scale is not None:
            g = g * scale
        avg = m.float().lerp_(g, 1 - b1)
        sq = v.float().mul_(b2).addcmul_(g, g, value=1 - b2)
        t = int(step.item())
        denom = sq.sqrt().div_(math.sqrt(1 - b2**t)).add_(eps)
        master.mul_(1 - lr * weight_decay).addcdiv_(avg, denom, value=-lr / (1 - b1**t))
        span = (
            n
            if not draws.strides
            else 1
            + sum((s - 1) * k for s, k in zip(master.shape, draws.strides, strict=True))
        )
        words = RoundingDraws(step, draws.key).words((span,), offset=draws.offset)
        noise = (
            words.as_strided(master.shape, draws.strides)
            if draws.strides
            else words.view_as(master)
        )
        for out, value, bits in ((m, avg, noise & 0xFFFF), (v, sq, noise >> 16)):
            raw = value.view(torch.int32)
            rounded = (raw >> 16) + (bits < (raw & 0xFFFF))
            rounded.masked_fill_(value.isnan(), 0x7FC0)
            out.copy_(rounded.to(torch.int16).view(torch.bfloat16))
        return
    if triton is None:
        raise RuntimeError("CUDA BF16 moments require Triton")
    block = 1024

    def stride(t: Tensor) -> tuple[int, ...]:
        return (1,) if t.is_contiguous() else t.stride()

    with torch.cuda.device(master.device):
        _adamw[(triton.cdiv(n, block),)](
            master,
            grad,
            m,
            v,
            step.to(master.device),
            scale if isinstance(scale, Tensor) else None,
            1.0 if isinstance(scale, Tensor) or scale is None else scale,
            n,
            draws.key,
            draws.offset,
            tuple(master.shape),
            draws.strides or (1,),
            stride(grad),
            stride(master),
            stride(m),
            1 - lr * weight_decay,
            1 - b1,
            b2,
            1 - b2,
            math.log(b1) if b1 else -math.inf,
            math.log(b2) if b2 else -math.inf,
            eps,
            lr,
            not draws.strides and draws.offset % 4 == 0,
            block,
        )
