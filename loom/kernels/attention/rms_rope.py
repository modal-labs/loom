"""Frozen BF16 RMSNorm with optional split-half rotary embedding."""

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
    eps: float,
    table_rows: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF: tl.constexpr,
    ROTARY: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
) -> None:
    # One token and a tile of heads share the same rotation table.
    pid = tl.program_id(0)
    token = pid // tl.cdiv(HEADS, BLOCK_H)
    heads = (pid % tl.cdiv(HEADS, BLOCK_H)) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.arange(0, HALF)
    # For partial RoPE, pair the two halves of the rotary prefix, then
    # pair consecutive blocks of the unrotated suffix for the RMS reduction.
    half_rot: tl.constexpr = ROTARY // 2
    first = (cols // half_rot) * ROTARY + cols % half_rot
    second = first + half_rot
    left = (token.to(tl.int64) * HEADS + heads[:, None]) * DIM + first[None, :]
    right = left + half_rot
    valid = (heads[:, None] < HEADS) & (cols[None, :] < DIM // 2)
    a = tl.load(x + left, valid, 0).to(tl.float32)
    b = tl.load(x + right, valid, 0).to(tl.float32)
    w0 = tl.load(gain + first, cols < DIM // 2, 0).to(tl.float32)
    w1 = tl.load(gain + second, cols < DIM // 2, 0).to(tl.float32)
    if ZERO_CENTERED:
        w0 += 1.0
        w1 += 1.0
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / DIM + eps)[:, None]
    if cos is not None:
        table = (token % table_rows) * ROTARY + cols
        c0 = tl.load(cos + table, cols < half_rot, 1).to(tl.float32)
        s0 = tl.load(sin + table, cols < half_rot, 0).to(tl.float32)
        c1 = tl.load(cos + table + half_rot, cols < half_rot, 1).to(tl.float32)
        s1 = tl.load(sin + table + half_rot, cols < half_rot, 0).to(tl.float32)
    if dy is None:
        if ZERO_CENTERED:
            u = (a * inv) * w0
            v = (b * inv) * w1
        else:
            # Standard RMSNorm rounds before the gain, zero-centered after.
            u = (a * inv).to(tl.bfloat16).to(tl.float32) * w0
            v = (b * inv).to(tl.bfloat16).to(tl.float32) * w1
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
                ((u * c0).to(tl.bfloat16) + (v * s1).to(tl.bfloat16)).to(tl.float32),
                ((v * c1).to(tl.bfloat16) - (u * s0).to(tl.bfloat16)).to(tl.float32),
            )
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


def _run(
    x: Tensor,
    gain: Tensor,
    eps: float,
    cos: Tensor | None,
    sin: Tensor | None,
    zero_centered: bool,
    dy: Tensor | None = None,
) -> Tensor:
    dim = x.size(-1)
    heads = x.size(-2) if cos is not None else 1
    block_h = min(8, next_power_of_2(heads))
    grid = (x.numel() // (dim * heads) * triton.cdiv(heads, block_h),)
    out = torch.empty_like(x)
    _rms_rope[grid](
        x,
        gain,
        cos,
        sin,
        dy,
        out,
        eps,
        cos.numel() // cos.size(-1) if cos is not None else 1,
        heads,
        dim,
        block_h,
        next_power_of_2(dim // 2),
        cos.size(-1) if cos is not None else dim,
        zero_centered,
        # RoPE rounds each BF16 product before adding. Contracting them to an
        # FMA changes about a quarter of the output elements on Blackwell.
        enable_fp_fusion=cos is None,
    )
    return out


class _RMSCtx(FunctionCtx[Tensor, Tensor, Tensor | None, Tensor | None]):
    eps: float
    zero_centered: bool


class _RMSNorm(Function):
    @staticmethod
    def forward(
        ctx: _RMSCtx,
        x: Tensor,
        gain: Tensor,
        eps: float,
        cos: Tensor | None,
        sin: Tensor | None,
        zero_centered: bool,
    ) -> Tensor:
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        ctx.save_for_backward(x, gain, cos, sin)
        return _run(x, gain, eps, cos, sin, zero_centered)

    @staticmethod
    def backward(
        ctx: _RMSCtx, dy: Tensor
    ) -> tuple[Tensor, None, None, None, None, None]:
        x, gain, cos, sin = ctx.saved_tensors
        return (
            _run(x, gain, ctx.eps, cos, sin, ctx.zero_centered, dy.contiguous()),
            None,
            None,
            None,
            None,
            None,
        )


def frozen_rms_norm(
    x: Tensor,
    gain: Tensor,
    eps: float,
    *,
    rotary: tuple[Tensor, Tensor] | None = None,
    zero_centered: bool = False,
) -> Tensor:
    """Normalize [B,T,H,D], optionally rotating a prefix of width R dividing D."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.size(-1) % 2
        or gain.shape != (x.size(-1),)
        or (
            gain.dtype != x.dtype
            and not (zero_centered and gain.dtype == torch.float32)
        )
        or gain.device != x.device
        or gain.requires_grad
    ):
        raise ValueError(
            "Expected CUDA BF16 inputs of even width and a frozen BF16 gain"
        )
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
    return _RMSNorm.apply(
        x.contiguous(), gain.contiguous(), eps, cos, sin, zero_centered
    )
