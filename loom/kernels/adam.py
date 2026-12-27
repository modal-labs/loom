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

    from .rounding import round_bf16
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

    # Preserve n alignment so the tail mask allows vectorized loads and stores.
    @triton.jit(do_not_specialize=["key", "offset"])
    def _adamw(
        Master: tl.tensor,
        Grad: tl.tensor,
        M: tl.tensor,
        V: tl.tensor,
        Step: tl.tensor,
        scale: tl.tensor,
        n: tl.int64,
        key: tl.int64,
        offset: tl.int64,
        shape: tl.tuple,
        strides: tl.tuple,
        layout: tl.tuple,
        hyperparams: tl.tuple,
        SCALE_PTR: tl.constexpr,
        ALIGNED: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        master_strides, grad_strides, moment_strides = layout
        lr, decay, eps, lerp, beta2, square, log_b1, log_b2 = hyperparams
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
        g *= tl.load(scale).to(tl.float32) if SCALE_PTR else scale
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
        tl.store(M + mi, round_bf16(m, noise << 16), valid)
        tl.store(V + mi, round_bf16(v, noise), valid)


def adamw_bf16_moments(
    master: Tensor,
    grad: Tensor,
    m: Tensor,
    v: Tensor,
    step: Tensor,
    draws: MomentDraws,
    scale: float | Tensor | None,
    group: dict,
) -> None:
    """Apply the unrounded FP32 update before storing the next moments."""
    n = master.numel()
    if not n:
        return
    b1, b2 = group["betas"]
    lr, eps = group["lr"], group["eps"]
    decay = 1 - lr * group["weight_decay"]
    scale = 1.0 if scale is None else scale
    if not master.is_cuda:
        g = grad.float() * scale
        avg = m.float().lerp_(g, 1 - b1)
        sq = v.float().mul_(b2).addcmul_(g, g, value=1 - b2)
        t = int(step.item())
        denom = sq.sqrt().div_(math.sqrt(1 - b2**t)).add_(eps)
        master.mul_(decay).addcdiv_(avg, denom, value=-lr / (1 - b1**t))
        rng = RoundingDraws(step, draws.key)
        if draws.strides:
            # Column shards skip the counters belonging to the other ranks.
            span = 1 + sum(
                (s - 1) * k for s, k in zip(master.shape, draws.strides, strict=True)
            )
            words = rng.words((span,), offset=draws.offset)
            noise = words.as_strided(master.shape, draws.strides)
        else:
            noise = rng.words(master.shape, offset=draws.offset)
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

    log_b1 = math.log(b1) if b1 else -math.inf
    log_b2 = math.log(b2) if b2 else -math.inf
    with torch.cuda.device(master.device):
        _adamw[(triton.cdiv(n, block),)](
            master,
            grad,
            m,
            v,
            step.to(master.device),
            scale,
            n,
            draws.key,
            draws.offset,
            tuple(master.shape),
            draws.strides or (1,),
            (stride(master), stride(grad), stride(m)),
            (lr, decay, eps, 1 - b1, b2, 1 - b2, log_b1, log_b2),
            SCALE_PTR=isinstance(scale, Tensor),
            ALIGNED=not draws.strides and draws.offset % 4 == 0,
            BLOCK=block,
        )
