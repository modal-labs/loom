"""Shared helpers for Triton kernels and their launchers."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.constexpr_function
def next_power_of_2(n: int) -> int:
    """Keep tile sizes constexpr even when SGLang overrides Triton's helper."""
    return 1 << (n - 1).bit_length() if n > 0 else 0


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
def mxfp8_exponent(magnitude: tl.tensor, STOCHASTIC: tl.constexpr) -> tl.tensor:
    # Input is the absolute maximum as FP32 bits.
    # RNE maps 464 to 448. Stochastic rounding needs both neighbors finite.
    limit: tl.constexpr = 0x600000 if STOCHASTIC else 0x680000
    # Adding the complement carries into the exponent precisely when the
    # mantissa exceeds the limit. Even a carry from exponent 255 gives 121.
    carry: tl.constexpr = 0x7FFFFF - limit
    exponent = ((magnitude.to(tl.uint32) + carry) >> 23).to(tl.int32)
    return tl.maximum(-127, exponent - 135)


@triton.jit
def blocked_scale_offset(
    row: tl.tensor, group: tl.tensor, tiles_k: tl.tensor
) -> tl.tensor:
    # Physical CUTLASS scale layout [m_tile, k_tile, 32, 4, 4].
    return (
        ((row.to(tl.int64) // 128) * tiles_k + group // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + group % 4
    )
