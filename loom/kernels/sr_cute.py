"""CuTe stochastic casts. Each aligned FP32 fragment consumes one Philox counter.

The seed already includes the stream ID. Offsets count logical input values,
independent of the physical layout of the resulting bytes.
"""

from __future__ import annotations

import cutlass as c
from cutlass import cute
from quack import rounding

from .blockscaled.common import _ptx
from .rounding import PHILOX_ROUNDS


def _has_cvt_rs() -> bool:
    arch = c.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    return arch in (c.Arch.sm_100a, c.Arch.sm_103a, c.Arch.sm_107a)


@cute.jit
def round_to_bf16_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round eight values using the low then high half of each word."""
    assert cute.size(x) == 8 and x.element_type == c.Float32
    words = rounding.philox(
        c.Uint64(offset // 8), c.Uint64(seed), n_rounds=PHILOX_ROUNDS
    )
    codes = cute.make_rmem_tensor(8, c.Uint16)
    if c.const_expr(_has_cvt_rs()):
        # Quack's BF16 conversion saturates infinities. Use non-saturating PTX
        # and complement the draws to match Loom's low16 > draw convention.
        pairs = cute.recast_tensor(codes, c.Int32)
        for j in c.range_constexpr(4):
            pairs[j] = _ptx(
                c.Int32,
                "cvt.rs.bf16x2.f32 $0,$2,$1,$3;",
                "=r,f,f,r",
                x[2 * j],
                x[2 * j + 1],
                c.Int32(~words[j]),
            )
    else:
        for i in c.range_constexpr(8):
            bits = x[i].bitcast(c.Uint32)
            draw = (words[i // 2] >> c.Uint32(16 * (i % 2))) & c.Uint32(0xFFFF)
            rounded = (bits >> c.Uint32(16)) + c.Uint32(
                (bits & c.Uint32(0xFFFF)) > draw
            )
            nan = (bits & c.Uint32(0x7FFFFFFF)) > c.Uint32(0x7F800000)
            codes[i] = c.Uint16(0x7FFF) if nan else c.Uint16(rounded)
    return cute.recast_tensor(codes, c.BFloat16)


@cute.jit
def round_to_fp8_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round sixteen values to E4M3, using one word per quartet."""
    assert cute.size(x) == 16 and x.element_type == c.Float32
    words = rounding.philox(
        c.Uint64(offset // 16), c.Uint64(seed), n_rounds=PHILOX_ROUNDS
    )
    codes = cute.make_rmem_tensor(4, c.Int32)
    convert = (
        rounding.cvt_f32x4_f8x4_rs
        if c.const_expr(_has_cvt_rs())
        else rounding.cvt_f32x4_f8x4_rs_sw
    )
    for j in c.range_constexpr(4):
        i = 4 * j
        codes[j] = convert(x[i], x[i + 1], x[i + 2], x[i + 3], words[j], "e4m3")
    return cute.recast_tensor(codes, c.Float8E4M3FN)


@cute.jit
def round_to_fp4_sr(x: cute.Tensor, seed: c.Uint64, offset: c.Int64) -> cute.Tensor:
    """Round sixteen values to E2M1 packed low nibble first in eight bytes."""
    assert cute.size(x) == 16 and x.element_type == c.Float32
    words = rounding.philox(
        c.Uint64(offset // 16), c.Uint64(seed), n_rounds=PHILOX_ROUNDS
    )
    codes = cute.make_rmem_tensor(4, c.Uint16)
    convert = (
        rounding.cvt_f32x4_e2m1x4_rs
        if c.const_expr(_has_cvt_rs())
        else rounding.cvt_f32x4_e2m1x4_rs_sw
    )
    for j in c.range_constexpr(4):
        i = 4 * j
        codes[j] = convert(x[i], x[i + 1], x[i + 2], x[i + 3], words[j])
    return cute.recast_tensor(codes, c.Uint8)
