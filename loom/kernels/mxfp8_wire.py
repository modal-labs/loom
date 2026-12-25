"""Stochastically rounded MXFP8 gradients for FSDP and ZeRO-1."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..block_scaled_tensor import BlockScaledTensor, empty_packed
from ..numerics import DType
from .rounding import RoundingDraws, RoundingKey, RoundingStream


def wire_bytes(n: int) -> int:
    """Byte length of n values and one scale per (possibly short) block."""
    if n < 0:
        raise ValueError("row width must be nonnegative")
    return n + (n + 31) // 32


def _cpu_pack(x: Tensor, rounding: RoundingDraws) -> Tensor:
    rows, n = x.shape
    invalid = ~x.isfinite()
    values = x.masked_fill(invalid, 0)
    if n % 32:
        from .blockscaled.cpu import encode_rows

        # Wire rows align to four Philox words. Pad only after generating draws.
        values = F.pad(values, (0, -n % 32))
        draws = rounding.uniform((rows, n + (-n % 4)))
        bank = empty_packed(values.shape, x.device, DType.MXFP8, None)
        encode_rows(values, bank, F.pad(draws, (0, -draws.size(1) % 32)))
    else:
        bank = BlockScaledTensor.quantize(values, DType.MXFP8, rounding=rounding)
    codes = bank.blocks[:, :n].view(torch.uint8).masked_fill_(invalid, 127)
    return torch.cat((codes, bank.scales), dim=1)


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
    rounding = key.draws(RoundingStream.GRAD_REDUCE_SCATTER)
    if not x.is_cuda:
        return _cpu_pack(x, rounding)
    import triton

    from .mxfp8_wire_cuda import pack_mxfp8_wire

    out = x.new_empty((rows, width), dtype=torch.uint8)
    with torch.cuda.device(x.device):
        native_sr = torch.cuda.get_device_capability(x.device)[0] == 10
        state = rounding.kernel_args(x.device)
        pack_mxfp8_wire[(triton.cdiv(n, 1024), rows)](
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
        values = packed[:, :n]
        if n % 32:
            values = F.pad(values, (0, -n % 32))
        bank = BlockScaledTensor(
            values.view(torch.float8_e4m3fn), packed[:, n:], format=DType.MXFP8
        )
        rows = bank.dequantize(dtype=torch.float32)[:, :n]
        out.copy_(rows[0])
        for src in rows[1:]:
            out.add_(src)
        return
    import triton

    from .mxfp8_wire_cuda import reduce_mxfp8_wire

    with torch.cuda.device(packed.device):
        fp8 = torch.cuda.get_device_capability(packed.device) >= (8, 9)
        reduce_mxfp8_wire[(triton.cdiv(n, 1024),)](
            packed, out, n, packed.stride(0), packed.size(0), fp8, 1024
        )
