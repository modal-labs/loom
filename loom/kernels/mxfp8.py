"""MXFP8 primitives for Triton kernels that fuse communication or activation math."""

from __future__ import annotations

import triton
import triton.language as tl

from .rounding import philox


@triton.jit
def decode_e8m0(code: tl.tensor, value: tl.tensor = None) -> tl.tensor:
    # Zero is 2**-127. Apply the reserved NaN code after any fused multiply.
    code = code.to(tl.int32)
    bits = tl.where(code == 0, 1 << 22, code << 23)
    scale = bits.to(tl.float32, bitcast=True)
    if value is not None:
        scale = value * scale
    return tl.where(code == 255, float("nan"), scale)


@triton.jit
def pack_sr(
    x0: tl.tensor,
    x1: tl.tensor,
    x2: tl.tensor,
    x3: tl.tensor,
    state: tl.tuple,
    block: tl.tensor,
) -> tl.tensor:
    # One Philox block supplies four packed FP8 conversions on Blackwell.
    a, b, c, d = philox(state, block)
    words = tl.join(tl.join(a, c), tl.join(b, d)).reshape(x0.shape)
    return tl.inline_asm_elementwise(
        "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
        constraints="=r,f,f,f,f,r",
        args=[x0, x1, x2, x3, words],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def encode_sr(
    x: tl.tensor, state: tl.tuple, first: tl.tensor, BLOCK: tl.constexpr
) -> tl.tensor:
    pos = first + tl.arange(0, BLOCK // 16)
    even, odd = tl.split(x.reshape(BLOCK // 2, 2))
    x0, x2 = tl.split(even.reshape(BLOCK // 4, 2))
    x1, x3 = tl.split(odd.reshape(BLOCK // 4, 2))
    packed = pack_sr(x0, x1, x2, x3, state, pos)
    return (
        (packed[:, None] >> (8 * tl.arange(0, 4)[None, :])).to(tl.uint8).reshape(BLOCK)
    )


@triton.jit
def scale_exponent(maximum: tl.tensor, STOCHASTIC: tl.constexpr = False) -> tl.tensor:
    # RNE maps 464 to 448. Stochastic rounding needs both neighbors finite.
    limit: tl.constexpr = 0x600000 if STOCHASTIC else 0x680000
    # Adding the complement carries into the exponent precisely when the
    # mantissa exceeds the limit. Even a carry from exponent 255 gives 121.
    magnitude = maximum.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    carry: tl.constexpr = 0x7FFFFF - limit
    exponent = ((magnitude + carry) >> 23).to(tl.int32)
    return tl.maximum(-127, exponent - 135)


@triton.jit
def scale_offset(row: tl.tensor, group: tl.tensor, tiles_k: tl.tensor) -> tl.tensor:
    # Physical CUTLASS scale layout [m_tile, k_tile, 32, 4, 4].
    return (
        ((row.to(tl.int64) // 128) * tiles_k + group // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + group % 4
    )
