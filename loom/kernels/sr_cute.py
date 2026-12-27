"""CuTe stochastic casts. Each aligned FP32 fragment consumes one Philox counter.

The seed already includes the stream ID. Offsets count logical input values,
independent of the physical layout of the resulting bytes. FP8 and FP4 use
Blackwell cvt.rs.
"""

from __future__ import annotations

import cutlass as c
from cutlass import cute
from quack.rounding import cvt_f32x4_e2m1x4_rs, cvt_f32x4_f8x4_rs, philox

from .rounding import PHILOX_ROUNDS


@cute.jit
def round_to_bf16_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round eight values using the low then high half of each word."""
    assert cute.size(x) == 8 and x.element_type == c.Float32
    words = philox(c.Uint64(offset // 8), c.Uint64(seed), n_rounds=PHILOX_ROUNDS)
    codes = cute.make_rmem_tensor(8, c.Uint16)
    for i in c.range_constexpr(8):
        bits = x[i].bitcast(c.Uint32)
        draw = (words[i // 2] >> c.Uint32(16 * (i % 2))) & c.Uint32(0xFFFF)
        rounded = (bits >> c.Uint32(16)) + c.Uint32((bits & c.Uint32(0xFFFF)) > draw)
        nan = (bits & c.Uint32(0x7FFFFFFF)) > c.Uint32(0x7F800000)
        codes[i] = c.Uint16(0x7FC0) if nan else c.Uint16(rounded)
    return cute.recast_tensor(codes, c.BFloat16)


@cute.jit
def round_to_fp8_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round sixteen values to E4M3, using one word per quartet."""
    assert cute.size(x) == 16 and x.element_type == c.Float32
    words = philox(c.Uint64(offset // 16), c.Uint64(seed), n_rounds=PHILOX_ROUNDS)
    codes = cute.make_rmem_tensor(4, c.Int32)
    for j in c.range_constexpr(4):
        i = 4 * j
        codes[j] = cvt_f32x4_f8x4_rs(
            x[i], x[i + 1], x[i + 2], x[i + 3], words[j], "e4m3"
        )
    return cute.recast_tensor(codes, c.Float8E4M3FN)


@cute.jit
def round_to_fp4_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round sixteen values to E2M1 packed low nibble first in eight bytes."""
    assert cute.size(x) == 16 and x.element_type == c.Float32
    words = philox(c.Uint64(offset // 16), c.Uint64(seed), n_rounds=PHILOX_ROUNDS)
    codes = cute.make_rmem_tensor(4, c.Uint16)
    for j in c.range_constexpr(4):
        i = 4 * j
        codes[j] = cvt_f32x4_e2m1x4_rs(x[i], x[i + 1], x[i + 2], x[i + 3], words[j])
    return cute.recast_tensor(codes, c.Uint8)
