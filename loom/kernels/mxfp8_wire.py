"""Stochastically rounded MXFP8 gradients for FSDP and ZeRO-1."""

from __future__ import annotations

import torch
from torch import Tensor

from .rounding import RoundingKey, RoundingStream


def wire_bytes(n: int) -> int:
    """Byte length of n values and one scale per (possibly short) block."""
    if n < 0:
        raise ValueError("row width must be nonnegative")
    return n + (n + 31) // 32


def _cpu_pack(x: Tensor, key: RoundingKey) -> Tensor:
    rows, n = x.shape
    z = torch.nn.functional.pad(x, (0, -n % 32)).view(rows, -1, 32)
    mantissa, exponent = torch.frexp(z.abs().masked_fill(~z.isfinite(), 0).amax(-1))
    power = (exponent - 9 + (mantissa > 448 / 512)).clamp(-127, 127)
    power = torch.where(mantissa == 0, -127, power)
    z = torch.ldexp(z, -power[..., None]).flatten(1)[:, :n]
    # Each row starts at a Philox block boundary.
    draws = n + (-n % 4)
    u = key.draws(rows * draws, RoundingStream.GRAD_REDUCE_SCATTER).uniform(
        (rows, draws)
    )[:, :n]
    _, e = torch.frexp(z.abs())
    unit = torch.exp2((e - 4).clamp_min(-9).float())
    v = z.abs() / unit
    lo = v.floor()
    z = torch.copysign((lo + (u < v - lo)) * unit, z)
    codes = z.to(torch.float8_e4m3fn).view(torch.uint8).masked_fill_(~z.isfinite(), 127)
    return torch.cat((codes, (power + 127).byte()), dim=1)


def pack_mxfp8(x: Tensor, *, key: RoundingKey) -> Tensor:
    """Round each FP32 gradient row into E4M3 codes followed by E8M0 scales."""
    if x.ndim != 2 or x.stride(1) != 1 or x.dtype != torch.float32:
        raise ValueError("expected a row-major FP32 gradient matrix")
    if key.device != x.device:
        raise ValueError("rounding key must be on the input device")
    rows, n = x.shape
    width = wire_bytes(n)
    if not x.numel():
        return x.new_empty((rows, width), dtype=torch.uint8)
    if not x.is_cuda:
        return _cpu_pack(x, key)
    import triton

    from .mxfp8_wire_cuda import _pack_mxfp8_wire

    out = x.new_empty((rows, width), dtype=torch.uint8)
    with torch.cuda.device(x.device):
        native_sr = torch.cuda.get_device_capability(x.device)[0] == 10
        state = key.draws(x.numel(), RoundingStream.GRAD_REDUCE_SCATTER).kernel_args(
            x.numel(), x.device
        )
        _pack_mxfp8_wire[(triton.cdiv(n, 1024), rows)](
            x, out, state, n, x.stride(0), width, native_sr, 1024
        )
    return out


def reduce_mxfp8(packed: Tensor, out: Tensor) -> None:
    """Sum received rows in source-rank order into a single FP32 gradient shard."""
    n = out.numel()
    if (
        packed.ndim != 2
        or packed.stride(1) != 1
        or packed.dtype != torch.uint8
        or packed.size(1) != wire_bytes(n)
    ):
        raise ValueError("invalid MXFP8 wire row")
    if (
        out.ndim != 1
        or not out.is_contiguous()
        or out.dtype != torch.float32
        or out.device != packed.device
    ):
        raise ValueError("expected a contiguous FP32 shard on the input device")
    if not packed.numel():
        out.zero_()
        return
    if not packed.is_cuda:
        values = packed[:, :n].view(torch.float8_e4m3fn).float()
        scales = packed[:, n:].view(torch.float8_e8m0fnu).float()
        rows = values * scales.repeat_interleave(32, dim=1)[:, :n]
        out.copy_(rows[0])
        for src in rows[1:]:
            out.add_(src)
        return
    import triton

    from .mxfp8_wire_cuda import _reduce_mxfp8_wire

    with torch.cuda.device(packed.device):
        fp8 = torch.cuda.get_device_capability(packed.device) >= (8, 9)
        _reduce_mxfp8_wire[(triton.cdiv(n, 1024),)](
            packed, out, n, packed.stride(0), packed.size(0), fp8, 1024
        )
