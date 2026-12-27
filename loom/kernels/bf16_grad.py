"""Stochastically rounded BF16 gradient exchange with FP32 reduction."""

from __future__ import annotations

import torch
from torch import Tensor

from .rounding import RoundingDraws

try:
    import triton
    import triton.language as tl

    from .rounding import philox_words
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _reduce(
        Rows: tl.tensor,
        Out: tl.tensor,
        n: tl.tensor,
        stride: tl.tensor,
        SOURCES: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        for i in range(SOURCES):
            src = Rows + i * stride.to(tl.int64)
            acc += tl.load(src + col, col < n, 0.0).to(tl.float32)
        tl.store(Out + col, acc, col < n)

    @triton.jit
    def _pack(
        Grad: tl.tensor,
        Out: tl.tensor,
        State: tl.tuple,
        n: tl.tensor,
        cols: tl.tensor,
        stride: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        start = tl.program_id(0).to(tl.int64) * BLOCK
        index = start + tl.arange(0, BLOCK)
        src = (index // cols) * stride + index % cols
        value = tl.load(Grad + src, index < n, 0)
        first = start // 4 + tl.arange(0, BLOCK // 4)
        words = philox_words(State, first).reshape(BLOCK)
        bits = value.to(tl.uint32, bitcast=True)
        # Increment the truncated magnitude with probability low_bits / 2**16.
        # Both signs share the same encoding, including subnormal magnitudes.
        rounded = (bits >> 16) + ((words >> 16) < (bits & 0xFFFF))
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
        result = rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(Out + index, result, index < n)


@torch.no_grad()
def pack_bf16(grad: Tensor, rounding: RoundingDraws) -> Tensor:
    """Pack an FP32 region of the rank-major send buffer, one draw per element."""
    if grad.ndim != 2 or grad.stride(1) != 1 or grad.dtype != torch.float32:
        raise ValueError("expected FP32 gradient rows")
    if not grad.is_cuda:
        bits = grad.view(torch.int32)
        draws = rounding.uniform(grad.shape)
        rounded = (bits >> 16) + (draws < (bits & 0xFFFF) * (2.0**-16))
        rounded.masked_fill_(grad.isnan(), 0x7FC0)
        return rounded.to(torch.int16).view(torch.bfloat16)

    if triton is None:
        raise RuntimeError("CUDA gradient packing requires Triton")
    out = grad.new_empty(grad.shape, dtype=torch.bfloat16)
    if grad.numel():
        with torch.cuda.device(grad.device):
            _pack[(triton.cdiv(grad.numel(), 1024),)](
                grad,
                out,
                rounding.kernel_args(grad.device),
                grad.numel(),
                grad.size(1),
                grad.stride(0),
                1024,
            )
    return out


def reduce_bf16(rows: Tensor, out: Tensor) -> None:
    """Sum exchanged BF16 rows in fixed source-rank order into an FP32 shard."""
    if (
        rows.dtype != torch.bfloat16
        or rows.ndim != 2
        or rows.stride(1) != 1
        or rows.device != out.device
        or out.dtype != torch.float32
        or out.shape != (rows.size(1),)
        or not out.is_contiguous()
    ):
        raise ValueError("expected BF16 rows and a contiguous FP32 output shard")
    if not rows.is_cuda or not rows.numel():
        out.zero_()
        for row in rows:
            out.add_(row)
        return
    if triton is None:
        raise RuntimeError("CUDA gradient reduction requires Triton")
    with torch.cuda.device(rows.device):
        _reduce[(triton.cdiv(out.numel(), 1024),)](
            rows, out, out.numel(), rows.stride(0), rows.size(0), 1024
        )
