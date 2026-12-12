"""Compact MXFP8 collective rows. Each row stores E4M3 bytes then E8M0 scales."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from .rounding_rng import SeedGenerator


def wire_bytes(n: int) -> int:
    """Byte length of n values and one scale per (possibly short) block."""
    if n < 0:
        raise ValueError("row width must be nonnegative")
    return n + (n + 31) // 32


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


def _cpu_pack(x: Tensor, rng: SeedGenerator | None) -> Tensor:
    rows, n = x.shape
    z = torch.nn.functional.pad(x.float(), (0, -n % 32)).view(rows, -1, 32)
    mantissa, exponent = torch.frexp(z.abs().masked_fill(~z.isfinite(), 0).amax(-1))
    limit = 464 if rng is None else 448
    power = (exponent - 9 + (mantissa > limit / 512)).clamp(-127, 127)
    power = torch.where(mantissa == 0, -127, power)
    z = torch.ldexp(z, -power[..., None]).flatten(1)[:, :n]
    if rng is not None:
        # Each row starts at a Philox block boundary.
        draws = n + (-n % 4)
        u = rng.reserve(rows * draws).uniform((rows, draws))[:, :n]
        _, e = torch.frexp(z.abs())
        unit = torch.exp2((e - 4).clamp_min(-9).float())
        v = z.abs() / unit
        lo = v.floor()
        z = torch.copysign((lo + (u < v - lo)) * unit, z)
    codes = z.to(torch.float8_e4m3fn).view(torch.uint8).masked_fill_(~z.isfinite(), 127)
    return torch.cat((codes, (power + 127).byte()), dim=1)


def pack_mxfp8(x: Tensor, *, rng: SeedGenerator | None = None) -> Tensor:
    """Quantize each row independently. Supplying a seed generator enables SR."""
    if (
        x.ndim != 2
        or x.stride(1) != 1
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected row-major FP32 or BF16 matrix")
    if rng is not None and rng.device != x.device:
        raise ValueError("seed generator must be on the input device")
    rows, n = x.shape
    width = wire_bytes(n)
    if not x.numel():
        return x.new_empty((rows, width), dtype=torch.uint8)
    if not x.is_cuda:
        return _cpu_pack(x, rng)
    state = None
    out = x.new_empty((rows, width), dtype=torch.uint8)
    with torch.cuda.device(x.device):
        major, minor = torch.cuda.get_device_capability(x.device)
        native_sr = rng is not None and major == 10
        if rng is not None:
            step = 16 if native_sr else 4
            draws = rows * triton.cdiv(n, step) * step
            reservation = (
                rng.reserve_rounding(draws) if native_sr else rng.reserve(draws)
            )
            state = reservation.device_state(draws, x.device)
        _pack_mxfp8_wire[(triton.cdiv(n, 1024), rows)](
            x,
            out,
            state,
            n,
            x.stride(0),
            width,
            native_sr,
            (major, minor) >= (8, 9),
            1024,
        )
    return out


def unpack_mxfp8(
    packed: Tensor, n: int, *, dtype: torch.dtype = torch.float32, reduce: bool = False
) -> Tensor:
    """Decode rows or sum them in source-rank order before the final dtype cast."""
    if (
        packed.ndim != 2
        or packed.stride(1) != 1
        or packed.dtype != torch.uint8
        or packed.size(1) != wire_bytes(n)
    ):
        raise ValueError("invalid MXFP8 wire row")
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected FP32 or BF16 output")
    rows = packed.size(0)
    shape = (n,) if reduce else (rows, n)
    if not packed.numel():
        return packed.new_zeros(shape, dtype=dtype)
    if not packed.is_cuda:
        values = packed[:, :n].view(torch.float8_e4m3fn).float()
        scales = packed[:, n:].view(torch.float8_e8m0fnu).float()
        out = values * scales.repeat_interleave(32, dim=1)[:, :n]
        if reduce:
            acc = out[0].clone()
            for src in out[1:]:
                acc.add_(src)
            out = acc
        return out.to(dtype)
    out = packed.new_empty(shape, dtype=dtype)
    with torch.cuda.device(packed.device):
        fp8 = torch.cuda.get_device_capability(packed.device) >= (8, 9)
        _unpack_mxfp8_wire[(triton.cdiv(n, 1024), 1 if reduce else rows)](
            packed, out, n, packed.stride(0), rows if reduce else 1, fp8, 1024
        )
    return out
