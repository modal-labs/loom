"""Stochastic rounding of FP32 tiles, with the same layout as sr_cute.

Pass a mixed seed and one aligned logical element offset per Philox block
(8 values for BF16, 16 for FP8 or FP4). Use cvt.rs where supported.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.language.semantic import TritonSemantic

from .rounding import PHILOX_ROUNDS

_ROUNDS = tl.constexpr(PHILOX_ROUNDS)


@tl.core.builtin
def _has_cvt_rs(_semantic: TritonSemantic) -> tl.constexpr:
    # Use the compile target, including for offline compilation.
    return tl.constexpr(_semantic.builder.options.arch in ("sm100", "sm103", "sm107"))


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
def bf16_from_pairs(x: tl.tensor, words: tl.tensor) -> tl.tensor:
    """Use one word per pair, low half first. Preserve infinities and NaN replay."""
    tl.static_assert(x.numel == 2 * words.numel)
    # Both paths add 65535 - draw so the carry matches low16 > draw on CPU.
    noise = ~words.to(tl.uint32)
    if _has_cvt_rs():
        lo, hi = tl.split(x.reshape(words.shape + (2,)))
        pair = tl.inline_asm_elementwise(
            "cvt.rs.bf16x2.f32 $0, $2, $1, $3;",
            constraints="=r,f,f,r",
            args=[lo, hi, noise],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        rounded = tl.join(pair & 0xFFFF, pair >> 16).reshape(x.shape)
    else:
        bits = x.to(tl.uint32, bitcast=True)
        add = tl.join(noise & 0xFFFF, noise >> 16).reshape(x.shape)
        rounded = (bits + add) >> 16
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FFF, rounded)
    return rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def round_to_bf16_sr(x: tl.tensor, seed: tl.tensor, offsets: tl.tensor) -> tl.tensor:
    """Round pairs with the low and high halves of each word, respectively."""
    tl.static_assert(x.dtype == tl.float32 and x.numel == offsets.numel * 8)
    tl.device_assert(offsets % 8 == 0, "BF16 offsets must be multiples of 8")
    return bf16_from_pairs(x, philox_words(seed, offsets // 8))


@triton.jit
def _round_code(x: tl.tensor, draw: tl.tensor, FP4: tl.constexpr) -> tl.tensor:
    """Emulate cvt.rs.satfinite for one E2M1 or E4M3 lane."""
    BIAS: tl.constexpr = 1 if FP4 else 7
    MANT: tl.constexpr = 1 if FP4 else 3
    SIGN: tl.constexpr = 8 if FP4 else 128
    bits = x.to(tl.uint32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    # Keep 16 fractional bits below the target code. Subnormal spacing is
    # fixed at 2**(1 - bias - mantissa), so use that grid below min normal.
    normal = (mag - ((127 - BIAS) << 23)) >> (23 - MANT - 16)
    sub = (tl.minimum(tl.abs(x), 1.0) * (1 << (15 + BIAS + MANT))).to(tl.uint32)
    fixed = tl.where(mag < ((128 - BIAS) << 23), sub, normal)
    code = tl.minimum((fixed + draw) >> 16, 7 if FP4 else 126)
    sign = (bits >> (28 if FP4 else 24)) & SIGN
    return tl.where(mag > 0x7F800000, SIGN - 1, sign | code)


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
    if not _has_cvt_rs():
        # Each odd lane uses its neighbor's 16 bits reversed. E2M1 pairs
        # bytes (0, 2) and (1, 3) instead of consecutive bytes.
        if FP4:
            words = libdevice.byte_perm(words.to(tl.int32), 0, 0x3120).to(tl.uint32)
        rev = libdevice.brev(words.to(tl.int32)).to(tl.uint32)
        a = _round_code(x0, words & 0xFFFF, FP4)
        b = _round_code(x1, rev >> 16, FP4)
        c = _round_code(x2, words >> 16, FP4)
        d = _round_code(x3, rev & 0xFFFF, FP4)
        WIDTH: tl.constexpr = 4 if FP4 else 8
        packed = a | (b << WIDTH) | (c << (2 * WIDTH)) | (d << (3 * WIDTH))
        return packed.to(tl.uint16 if FP4 else tl.uint32)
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
