"""Compact MXFP8 collective rows. Each row stores E4M3 bytes then E8M0 scales."""

from __future__ import annotations

import torch
from torch import Tensor

from .rounding import RoundingKey, RoundingStream


def wire_bytes(n: int) -> int:
    """Byte length of n values and one scale per (possibly short) block."""
    if n < 0:
        raise ValueError("row width must be nonnegative")
    return n + (n + 31) // 32


def _cpu_pack(x: Tensor, key: RoundingKey | None) -> Tensor:
    rows, n = x.shape
    z = torch.nn.functional.pad(x.float(), (0, -n % 32)).view(rows, -1, 32)
    mantissa, exponent = torch.frexp(z.abs().masked_fill(~z.isfinite(), 0).amax(-1))
    limit = 464 if key is None else 448
    power = (exponent - 9 + (mantissa > limit / 512)).clamp(-127, 127)
    power = torch.where(mantissa == 0, -127, power)
    z = torch.ldexp(z, -power[..., None]).flatten(1)[:, :n]
    if key is not None:
        # Each row starts at a Philox block boundary.
        draws = n + (-n % 4)
        u = key.draws(rows * draws, RoundingStream.WIRE).uniform((rows, draws))[:, :n]
        _, e = torch.frexp(z.abs())
        unit = torch.exp2((e - 4).clamp_min(-9).float())
        v = z.abs() / unit
        lo = v.floor()
        z = torch.copysign((lo + (u < v - lo)) * unit, z)
    codes = z.to(torch.float8_e4m3fn).view(torch.uint8).masked_fill_(~z.isfinite(), 127)
    return torch.cat((codes, (power + 127).byte()), dim=1)


def pack_mxfp8(x: Tensor, *, key: RoundingKey | None = None) -> Tensor:
    """Quantize each row independently. Supplying a rounding key enables SR."""
    if (
        x.ndim != 2
        or x.stride(1) != 1
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected row-major FP32 or BF16 matrix")
    if key is not None and key.device != x.device:
        raise ValueError("rounding key must be on the input device")
    rows, n = x.shape
    width = wire_bytes(n)
    if not x.numel():
        return x.new_empty((rows, width), dtype=torch.uint8)
    if not x.is_cuda:
        return _cpu_pack(x, key)
    import triton

    from .mxfp8_wire_cuda import _pack_mxfp8_wire

    state = None
    out = x.new_empty((rows, width), dtype=torch.uint8)
    with torch.cuda.device(x.device):
        major, minor = torch.cuda.get_device_capability(x.device)
        native_sr = key is not None and major == 10
        if key is not None:
            step = 16 if native_sr else 4
            draws = rows * triton.cdiv(n, step) * step
            reservation = (
                key.packed(draws, RoundingStream.WIRE)
                if native_sr
                else key.draws(draws, RoundingStream.WIRE)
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
    import triton

    from .mxfp8_wire_cuda import _unpack_mxfp8_wire

    out = packed.new_empty(shape, dtype=dtype)
    with torch.cuda.device(packed.device):
        fp8 = torch.cuda.get_device_capability(packed.device) >= (8, 9)
        _unpack_mxfp8_wire[(triton.cdiv(n, 1024), 1 if reduce else rows)](
            packed, out, n, packed.stride(0), rows if reduce else 1, fp8, 1024
        )
    return out
