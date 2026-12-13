"""Triton kernels for MXFP8 collective rows."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _encode_sr(
    x: tl.tensor, state: tl.tensor, first: tl.tensor, BLOCK: tl.constexpr
) -> tl.tensor:
    # One Philox block supplies four packed FP8 conversions on Blackwell.
    pos = first + tl.arange(0, BLOCK // 16)
    a, b, c, d = tl.randint4x(tl.load(state), tl.load(state + 1) + pos.to(tl.uint64))
    words = tl.join(tl.join(a, c), tl.join(b, d)).reshape(BLOCK // 4)
    even, odd = tl.split(x.reshape(BLOCK // 2, 2))
    x0, x2 = tl.split(even.reshape(BLOCK // 4, 2))
    x1, x3 = tl.split(odd.reshape(BLOCK // 4, 2))
    packed = tl.inline_asm_elementwise(
        "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
        constraints="=r,f,f,f,f,r",
        args=[x0, x1, x2, x3, words],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return (
        (packed[:, None] >> (8 * tl.arange(0, 4)[None, :])).to(tl.uint8).reshape(BLOCK)
    )


@triton.jit
def _pack_mxfp8_wire(
    x: tl.tensor,
    out: tl.tensor,
    state: tl.tensor,
    n: tl.tensor,
    stride: tl.tensor,
    width: tl.tensor,
    NATIVE_SR: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    start = tl.program_id(0).to(tl.int64) * BLOCK
    cols = start + tl.arange(0, BLOCK)
    v = tl.load(x + row * stride + cols, cols < n, 0).to(tl.float32)
    mag = tl.abs(v).to(tl.int32, bitcast=True)
    finite = mag < 0x7F800000
    maximum = tl.max(tl.where(finite, mag, 0).reshape(BLOCK // 32, 32), axis=1)
    # RNE maps the midpoint 464 to 448. SR needs both neighbors finite.
    limit: tl.constexpr = 0x680000 if state is None else 0x600000
    scale = tl.maximum(0, (maximum >> 23) - 8 + ((maximum & 0x7FFFFF) > limit))
    inv = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    z = (v.reshape(BLOCK // 32, 32) * inv[:, None]).reshape(BLOCK)
    if NATIVE_SR:
        q = _encode_sr(z, state, row * tl.cdiv(n, 16) + start // 16, BLOCK)
    elif state is None and FP8:
        q = z.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        # Software conversion for GPUs without cvt.rs. The smallest step
        # between E4M3 subnormals is 2^-9.
        sign = (v.to(tl.uint32, bitcast=True) >> 24) & 128
        exponent = tl.maximum(121, tl.abs(z).to(tl.int32, bitcast=True) >> 23)
        units = tl.abs(z) * ((257 - exponent) << 23).to(tl.float32, bitcast=True)
        if state is None:
            rounded = libdevice.rint(units)
        else:
            first = row * tl.cdiv(n, 4) + start // 4 + tl.arange(0, BLOCK // 4)
            a, b, c, d = tl.randint4x(
                tl.load(state), tl.load(state + 1) + first.to(tl.uint64)
            )
            words = tl.join(tl.join(a, c), tl.join(b, d)).reshape(BLOCK)
            u = (words >> 8).to(tl.float32) * 2.0**-24
            lo = tl.floor(units)
            rounded = lo + (u < units - lo)
        q = (sign | ((exponent - 121) * 8 + rounded.to(tl.int32))).to(tl.uint8)
    out += row * width
    tl.store(out + cols, tl.where(finite, q, 127), cols < n)
    groups = start // 32 + tl.arange(0, BLOCK // 32)
    tl.store(out + n + groups, scale, groups * 32 < n)


@triton.jit
def _unpack_mxfp8_wire(
    packed: tl.tensor,
    out: tl.tensor,
    n: tl.tensor,
    stride: tl.tensor,
    SOURCES: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in range(SOURCES):
        base = packed + (row + i) * stride
        q = tl.load(base + cols, cols < n, 0)
        s = tl.load(base + n + cols // 32, cols < n, 0).to(tl.int32)
        scale = tl.where(s == 0, 1 << 22, s << 23).to(tl.float32, bitcast=True)
        if FP8:
            value = q.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            exp = (q.to(tl.int32) & 127) >> 3
            step = ((tl.maximum(1, exp) + 117) << 23).to(tl.float32, bitcast=True)
            value = step * ((q & 7) + 8 * (exp != 0))
            value = tl.where(q & 128 != 0, -value, value)
            value = tl.where(q & 127 == 127, float("nan"), value)
        decoded = tl.where(s == 255, float("nan"), value * scale)
        if SOURCES == 1:
            acc = decoded
        else:
            acc += decoded
    tl.store(out + row * n + cols, acc, cols < n)
