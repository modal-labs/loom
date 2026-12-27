"""Stochastic rounding of FP32 tiles, with the same layout as sr_cute.

Pass a mixed seed and one aligned logical element offset per Philox block
(8 values for BF16, 16 for FP8 or FP4). FP8 and FP4 use Blackwell cvt.rs.
"""

from __future__ import annotations

import triton
import triton.language as tl

from .rounding import PHILOX_ROUNDS

_ROUNDS = tl.constexpr(PHILOX_ROUNDS)


@triton.jit
def philox_words(seed: tl.tensor, block: tl.tensor) -> tl.tensor:
    a, b, c, d = tl.randint4x(seed, block.to(tl.uint64), n_rounds=_ROUNDS)
    return tl.join(tl.join(a, c), tl.join(b, d))


@triton.jit
def philox_word(seed: tl.tensor, pos: tl.tensor) -> tl.tensor:
    """Select one word per position for uneven or strided shards."""
    a, b, c, d = tl.randint4x(seed, (pos // 4).to(tl.uint64), n_rounds=_ROUNDS)
    return tl.where(
        pos & 2 != 0, tl.where(pos & 1 != 0, d, c), tl.where(pos & 1 != 0, b, a)
    )


@triton.jit
def bf16_from_words(x: tl.tensor, words: tl.tensor) -> tl.tensor:
    """Use the high 16 bits of each word as the draw."""
    bits = x.to(tl.uint32, bitcast=True)
    # Adding 65535 - draw carries iff low16 > draw.
    rounded = (bits + ((~words.to(tl.uint32)) >> 16)) >> 16
    rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
    return rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def round_to_bf16_sr(x: tl.tensor, seed: tl.tensor, offsets: tl.tensor) -> tl.tensor:
    """Round pairs with the low and high halves of each word, respectively."""
    tl.static_assert(x.dtype == tl.float32 and x.numel == offsets.numel * 8)
    tl.device_assert(offsets % 8 == 0, "BF16 offsets must be multiples of 8")
    words = philox_words(seed, offsets // 8)
    return bf16_from_words(x, tl.join(words << 16, words).reshape(x.shape))


@triton.jit
def _round_quads(
    x: tl.tensor, seed: tl.tensor, offsets: tl.tensor, FP4: tl.constexpr
) -> tl.tensor:
    tl.static_assert(x.dtype == tl.float32 and x.numel == offsets.numel * 16)
    tl.device_assert(offsets % 16 == 0, "FP8/FP4 offsets must be multiples of 16")
    words = philox_words(seed, offsets // 16)
    even, odd = tl.split(x.reshape(words.shape + (2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    # The first PTX operand lands in the most significant bits.
    return tl.inline_asm_elementwise(
        "cvt.rs.satfinite.e2m1x4.f32 $0, {$4,$3,$2,$1}, $5;"
        if FP4
        else "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
        constraints="=h,f,f,f,f,r" if FP4 else "=r,f,f,f,f,r",
        args=[x0, x1, x2, x3, words],
        dtype=tl.uint16 if FP4 else tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def round_to_fp8_sr(x: tl.tensor, seed: tl.tensor, offsets: tl.tensor) -> tl.tensor:
    """Return an E4M3FN tile with the input shape."""
    q = _round_quads(x, seed, offsets, False)
    pairs = tl.join(q.to(tl.uint16), (q >> 16).to(tl.uint16))
    codes = tl.join(pairs.to(tl.uint8), (pairs >> 8).to(tl.uint8))
    return codes.reshape(x.shape).to(tl.float8e4nv, bitcast=True)


@triton.jit
def round_to_fp4_sr(x: tl.tensor, seed: tl.tensor, offsets: tl.tensor) -> tl.tensor:
    """Pack two E2M1 values per uint8, first value in the low nibble."""
    tl.static_assert(x.shape[-1] % 2 == 0)
    q = _round_quads(x, seed, offsets, True)
    codes = tl.join(q.to(tl.uint8), (q >> 8).to(tl.uint8))
    return codes.reshape(x.shape[:-1] + (x.shape[-1] // 2,))
