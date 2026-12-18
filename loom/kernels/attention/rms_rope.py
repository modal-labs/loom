"""BF16 RMSNorm with optional split-half rotary embedding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _rms_rope(
    x: tl.tensor,
    gain: tl.tensor,
    cos: tl.tensor,
    sin: tl.tensor,
    dy: tl.tensor,
    out: tl.tensor,
    dg: tl.tensor,
    tiles: int,
    eps: float,
    table_rows: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF: tl.constexpr,
    ROTARY: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    SCALAR_GAIN: tl.constexpr,
) -> None:
    cols = tl.arange(0, HALF)
    # For partial RoPE, pair the two halves of the rotary prefix, then
    # pair consecutive blocks of the unrotated suffix for the RMS reduction.
    half_rot: tl.constexpr = ROTARY // 2
    first = (cols // half_rot) * ROTARY + cols % half_rot
    second = first + half_rot
    if gain is None:
        w0, w1 = SCALAR_GAIN, SCALAR_GAIN
    else:
        w0 = tl.load(gain + first, cols < DIM // 2, 0).to(tl.float32)
        w1 = tl.load(gain + second, cols < DIM // 2, 0).to(tl.float32)
    if ZERO_CENTERED:
        w0 += 1.0
        w1 += 1.0

    start = tl.program_id(0)
    # Only trainable gains need a grid-stride loop. Accumulate a deterministic
    # FP32 partial per program while dX has the normalized inputs in registers.
    repeats = 1
    if dg is not None:
        dg0 = tl.zeros((HALF,), tl.float32)
        dg1 = tl.zeros((HALF,), tl.float32)
        repeats = tl.cdiv(tiles - start, tl.num_programs(0))
    for i in range(repeats):
        # One token and a tile of heads share the same rotation table.
        pid = start + i * tl.num_programs(0)
        token = pid // tl.cdiv(HEADS, BLOCK_H)
        heads = (pid % tl.cdiv(HEADS, BLOCK_H)) * BLOCK_H + tl.arange(0, BLOCK_H)
        left = (token.to(tl.int64) * HEADS + heads[:, None]) * DIM + first[None, :]
        right = left + half_rot
        valid = (heads[:, None] < HEADS) & (cols[None, :] < DIM // 2)
        a = tl.load(x + left, valid, 0).to(tl.float32)
        b = tl.load(x + right, valid, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / DIM + eps)[:, None]
        if cos is not None:
            table = (token % table_rows) * ROTARY + cols
            c0 = tl.load(cos + table, cols < half_rot, 1).to(tl.float32)
            s0 = tl.load(sin + table, cols < half_rot, 0).to(tl.float32)
            c1 = tl.load(cos + table + half_rot, cols < half_rot, 1).to(tl.float32)
            s1 = tl.load(sin + table + half_rot, cols < half_rot, 0).to(tl.float32)
        if dy is None or dg is not None:
            na, nb = a * inv, b * inv
            if not ZERO_CENTERED:
                # Standard RMSNorm rounds before the gain, zero-centered after.
                na = na.to(tl.bfloat16).to(tl.float32)
                nb = nb.to(tl.bfloat16).to(tl.float32)
        if dy is None:
            u, v = na * w0, nb * w1
            if cos is not None:
                u = u.to(tl.bfloat16).to(tl.float32)
                v = v.to(tl.bfloat16).to(tl.float32)
                u, v = (
                    (u * c0).to(tl.bfloat16) - (v * s0).to(tl.bfloat16),
                    (v * c1).to(tl.bfloat16) + (u * s1).to(tl.bfloat16),
                )
        else:
            u = tl.load(dy + left, valid, 0).to(tl.float32)
            v = tl.load(dy + right, valid, 0).to(tl.float32)
            if cos is not None:
                u, v = (
                    ((u * c0).to(tl.bfloat16) + (v * s1).to(tl.bfloat16)).to(
                        tl.float32
                    ),
                    ((v * c1).to(tl.bfloat16) - (u * s0).to(tl.bfloat16)).to(
                        tl.float32
                    ),
                )
            if dg is not None:
                # The gain sees the gradient after undoing the rotation.
                ga, gb = u * na, v * nb
                if not ZERO_CENTERED:
                    ga = ga.to(tl.bfloat16).to(tl.float32)
                    gb = gb.to(tl.bfloat16).to(tl.float32)
                dg0 += tl.sum(ga, 0)
                dg1 += tl.sum(gb, 0)
            if ZERO_CENTERED:
                u, v = u * w0, v * w1
            else:
                u = (u * w0).to(tl.bfloat16).to(tl.float32)
                v = (v * w1).to(tl.bfloat16).to(tl.float32)
            dot = tl.sum(u * a + v * b, 1)[:, None] / DIM
            coeff = dot * inv * inv
            u, v = (u - a * coeff) * inv, (v - b * coeff) * inv
        tl.store(out + left, u, valid)
        tl.store(out + right, v, valid)
    if dg is not None:
        tl.store(dg + start * DIM + first, dg0, cols < DIM // 2)
        tl.store(dg + start * DIM + second, dg1, cols < DIM // 2)


def _run(
    x: Tensor,
    gain: Tensor | None,
    scalar_gain: float,
    eps: float,
    cos: Tensor | None,
    sin: Tensor | None,
    zero_centered: bool,
    dy: Tensor | None = None,
    need_gain_grad: bool = False,
) -> tuple[Tensor, Tensor | None]:
    dim = x.size(-1)
    heads = x.size(-2) if x.ndim == 4 else 1
    block_h = min(8, next_power_of_2(heads))
    tiles = x.numel() // (dim * heads) * triton.cdiv(heads, block_h)
    # Bound temporary storage independently of sequence length.
    programs = min(tiles, 1024) if need_gain_grad else tiles
    partials = (
        x.new_empty((programs, dim), dtype=torch.float32) if need_gain_grad else None
    )
    out = torch.empty_like(x)
    _rms_rope[(programs,)](
        x,
        gain,
        cos,
        sin,
        dy,
        out,
        partials,
        tiles,
        eps,
        cos.numel() // cos.size(-1) if cos is not None else 1,
        heads,
        dim,
        block_h,
        next_power_of_2(dim // 2),
        cos.size(-1) if cos is not None else dim,
        zero_centered,
        scalar_gain,
        # RoPE rounds each BF16 product before adding. Contracting them to an
        # FMA changes about a quarter of the output elements on Blackwell.
        enable_fp_fusion=cos is None,
    )
    if partials is not None:
        assert gain is not None
        return out, partials.sum(0).to(gain.dtype)
    return out, None


class _RMSCtx(FunctionCtx[Tensor, Tensor | None, Tensor | None, Tensor | None]):
    eps: float
    zero_centered: bool
    scalar_gain: float


class _RMSNorm(Function):
    @staticmethod
    def forward(
        ctx: _RMSCtx,
        x: Tensor,
        gain: Tensor | float,
        eps: float,
        cos: Tensor | None,
        sin: Tensor | None,
        zero_centered: bool,
    ) -> Tensor:
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        weight = gain if isinstance(gain, Tensor) else None
        ctx.scalar_gain = 1.0 if isinstance(gain, Tensor) else gain
        ctx.save_for_backward(x, weight, cos, sin)
        return _run(x, weight, ctx.scalar_gain, eps, cos, sin, zero_centered)[0]

    @staticmethod
    def backward(
        ctx: _RMSCtx, dy: Tensor
    ) -> tuple[Tensor, Tensor | None, None, None, None, None]:
        x, gain, cos, sin = ctx.saved_tensors
        dx, dg = _run(
            x,
            gain,
            ctx.scalar_gain,
            ctx.eps,
            cos,
            sin,
            ctx.zero_centered,
            dy.contiguous(),
            ctx.needs_input_grad[1],
        )
        return dx, dg, None, None, None, None


def rms_norm(
    x: Tensor,
    gain: Tensor | float,
    eps: float,
    *,
    rotary: tuple[Tensor, Tensor] | None = None,
    zero_centered: bool = False,
) -> Tensor:
    """Normalize with a fixed scalar or learned vector before optional split-half RoPE."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.size(-1) % 2:
        raise ValueError("Expected even-width CUDA BF16 inputs")
    if isinstance(gain, Tensor):
        if (
            gain.shape != (x.size(-1),)
            or (
                gain.dtype != x.dtype
                and not (zero_centered and gain.dtype == torch.float32)
            )
            or gain.device != x.device
        ):
            raise ValueError(
                "Expected a matching gain (FP32 allowed for zero-centered RMSNorm)"
            )
        gain = gain.contiguous()
    cos = sin = None
    if rotary is not None:
        cos, sin = rotary
        if (
            x.ndim != 4
            or cos.ndim != 3
            or cos.shape[0] not in (1, x.size(0))
            or cos.size(1) != x.size(1)
            or cos.size(-1) < 2
            or cos.size(-1) % 2
            or x.size(-1) % cos.size(-1)
            or sin.shape != cos.shape
            or any(
                t.dtype != x.dtype or t.device != x.device or t.requires_grad
                for t in rotary
            )
        ):
            raise ValueError("Expected frozen, matching split-half BF16 rotary tables")
        cos, sin = cos.contiguous(), sin.contiguous()
    return _RMSNorm.apply(x.contiguous(), gain, eps, cos, sin, zero_centered)
