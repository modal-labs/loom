"""Interleaved RoPE on the tail of each latent, optionally simulating KV storage."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from loom.numerics import DType

from ...autograd import Function, FunctionCtx


@triton.jit
def _round_pair(x: tl.tensor, y: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    return tl.inline_asm_elementwise(
        """{
        .reg .b8 codes;
        .reg .b32 halves;
        .reg .b16 lo,hi;
        cvt.rn.satfinite.e2m1x2.f32 codes,$3,$2;
        cvt.rn.f16x2.e2m1x2 halves,codes;
        mov.b32 {lo,hi}, halves;
        cvt.f32.f16 $0, lo;
        cvt.f32.f16 $1, hi;
        }""",
        constraints="=f,=f,f,f",
        args=[x, y],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _latent_rope(
    X: tl.tensor,
    Table: tl.tensor,
    Out: tl.tensor,
    size: tl.tensor,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    ROTARY: tl.constexpr,
    INVERSE: tl.constexpr,
    FORMAT: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    col = base + tl.arange(0, TILE)
    vals = tl.load(X + col, col < size, 0.0).to(Table.dtype.element_ty)
    a, b = tl.split(vals.reshape(TILE // 2, 2))
    pairs = base // 2 + tl.arange(0, TILE // 2)
    pos = pairs % (WIDTH // 2) - (WIDTH - ROTARY) // 2
    row = pairs // (WIDTH // 2 * HEADS)
    mask = (pos >= 0) & (pairs < size // 2)
    cos = tl.load(Table + row * ROTARY + pos * 2, mask, 1.0)
    sin = tl.load(Table + row * ROTARY + pos * 2 + 1, mask, 0.0)
    if INVERSE:
        sin = -sin
    if Table.dtype.element_ty == tl.bfloat16:
        x = tl.fma(a, cos, -(b * sin)).to(tl.float32)
        y = tl.fma(a, sin, b * cos).to(tl.float32)
    else:
        x = (a * cos - b * sin).to(tl.bfloat16).to(tl.float32)
        y = (b * cos + a * sin).to(tl.bfloat16).to(tl.float32)
    if FORMAT != "bf16":
        PAIRS: tl.constexpr = 8 if FORMAT == "nvfp4" else 16
        peak = tl.max(
            tl.maximum(tl.abs(x), tl.abs(y)).reshape(TILE // 2 // PAIRS, PAIRS), 1
        )
        if FORMAT == "nvfp4":
            scale = (
                tl.div_rn(tl.maximum(peak, 6.0 * 0.001953125), 6.0)
                .to(tl.float8e4nv)
                .to(tl.float32)
            )
        else:
            if FORMAT == "mxfp8":
                raw = tl.maximum(peak, 1.0e-4) * (1.0 / 448.0)
            else:
                raw = tl.maximum(peak, 6.0 * 1.17549435e-38) * (1.0 / 6.0)
            bits = raw.to(tl.int32, bitcast=True)
            scale = ((bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        s = tl.broadcast_to(scale[:, None], (TILE // 2 // PAIRS, PAIRS)).reshape(
            TILE // 2
        )
        if FORMAT == "mxfp8":
            x = (x / s).to(tl.float8e4nv).to(tl.float32) * s
            y = (y / s).to(tl.float8e4nv).to(tl.float32) * s
        else:
            # Approximate division can move an exact halfway value past
            # the rounding boundary when the E4M3 scale isn't a power of 2.
            if FORMAT == "nvfp4":
                x, y = _round_pair(tl.div_rn(x, s), tl.div_rn(y, s))
            else:
                x, y = _round_pair(x / s, y / s)
            x = x * s
            y = y * s
    tl.store(Out + col, tl.join(x, y).reshape(TILE), col < size)


def _apply(x: Tensor, table: Tensor, inverse: bool, fmt: DType) -> Tensor:
    if (
        table.ndim != 2
        or x.size(-1) % 32
        or table.size(-1) % 2
        or table.size(-1) > x.size(-1)
        or x.dtype != torch.bfloat16
        or table.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("Expected BF16 latent heads and an FP32 or BF16 rotary table")
    if not x.numel():
        return x
    if not table.size(0) or x.numel() % (x.size(-1) * table.size(0)):
        raise ValueError("The rotary table needs one row per token")
    x = x.contiguous()
    out = torch.empty_like(x)
    heads = x.numel() // (x.size(-1) * table.size(0))
    _latent_rope[(triton.cdiv(x.numel(), 1024),)](
        x,
        table.contiguous(),
        out,
        x.numel(),
        x.size(-1),
        heads,
        table.size(1),
        inverse,
        fmt.value,
        1024,
        enable_fp_fusion=True,
    )
    return out


class _RotaryContext(FunctionCtx):
    inverse: bool


class _LatentRoPE(Function):
    @staticmethod
    def forward(
        ctx: _RotaryContext, x: Tensor, table: Tensor, inverse: bool, fmt: DType
    ) -> Tensor:
        ctx.save_for_backward(table)
        ctx.inverse = inverse
        return _apply(x, table, inverse, fmt)

    @staticmethod
    def backward(ctx: _RotaryContext, grad: Tensor) -> tuple[Tensor, None, None, None]:
        # Straight-through estimator for the reduced-precision storage round trip.
        (table,) = ctx.saved_tensors
        return _apply(grad, table, not ctx.inverse, DType.BF16), None, None, None


def latent_rope(
    x: Tensor, table: Tensor, *, inverse: bool = False, format: DType = DType.BF16
) -> Tensor:
    if format not in (DType.BF16, DType.MXFP4, DType.NVFP4, DType.MXFP8):
        raise ValueError("Unsupported latent storage format")
    return _LatentRoPE.apply(x, table, inverse, format)
