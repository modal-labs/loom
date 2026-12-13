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
) -> None:
    # One token and a tile of heads share the same rotation table.
    pid = tl.program_id(0)
    token = pid // tl.cdiv(HEADS, BLOCK_H)
    heads = (pid % tl.cdiv(HEADS, BLOCK_H)) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.arange(0, HALF)
    left = (token.to(tl.int64) * HEADS + heads[:, None]) * DIM + cols[None, :]
    right = left + DIM // 2
    valid = (heads[:, None] < HEADS) & (cols[None, :] < DIM // 2)
    a = tl.load(x + left, valid, 0).to(tl.float32)
    b = tl.load(x + right, valid, 0).to(tl.float32)
    w0 = tl.load(gain + cols, cols < DIM // 2, 0).to(tl.float32)
    w1 = tl.load(gain + DIM // 2 + cols, cols < DIM // 2, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / DIM + eps)[:, None]
    if cos is not None:
        table = (token % table_rows) * DIM + cols
        c0 = tl.load(cos + table, cols < DIM // 2, 0).to(tl.float32)
        s0 = tl.load(sin + table, cols < DIM // 2, 0).to(tl.float32)
        c1 = tl.load(cos + table + DIM // 2, cols < DIM // 2, 0).to(tl.float32)
        s1 = tl.load(sin + table + DIM // 2, cols < DIM // 2, 0).to(tl.float32)
    if dy is None:
        # Match BF16 rounding at the normalization, gain and RoPE products.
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
        cos.numel() // dim if cos is not None else 1,
        heads,
        dim,
        block_h,
        next_power_of_2(dim // 2),
        # RoPE rounds each BF16 product before adding. Contracting them to an
        # FMA changes about a quarter of the output elements on Blackwell.
        enable_fp_fusion=cos is None,
    )
    return out


class _RMSCtx(FunctionCtx[Tensor, Tensor, Tensor | None, Tensor | None]):
    eps: float


class _RMSNorm(Function):
    @staticmethod
    def forward(
        ctx: _RMSCtx,
        x: Tensor,
        gain: Tensor,
        eps: float,
        cos: Tensor | None,
        sin: Tensor | None,
    ) -> Tensor:
        ctx.eps = eps
        ctx.save_for_backward(x, gain, cos, sin)
        return _run(x, gain, eps, cos, sin)

    @staticmethod
    def backward(ctx: _RMSCtx, dy: Tensor) -> tuple[Tensor, None, None, None, None]:
        x, gain, cos, sin = ctx.saved_tensors
        return _run(x, gain, ctx.eps, cos, sin, dy.contiguous()), None, None, None, None


def frozen_rms_norm(
    x: Tensor, gain: Tensor, eps: float, *, rotary: tuple[Tensor, Tensor] | None = None
) -> Tensor:
    """Normalize the last dimension. Rotary tables are [1 or B,T,D] for [B,T,H,D]."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.size(-1) % 2
        or gain.shape != (x.size(-1),)
        or gain.dtype != x.dtype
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
            or cos.shape[1:] != (x.size(1), x.size(-1))
            or sin.shape != cos.shape
            or any(
                t.dtype != x.dtype or t.device != x.device or t.requires_grad
                for t in rotary
            )
        ):
            raise ValueError("Expected frozen, matching split-half BF16 rotary tables")
        cos, sin = cos.contiguous(), sin.contiguous()
    return _RMSNorm.apply(x.contiguous(), gain.contiguous(), eps, cos, sin)
