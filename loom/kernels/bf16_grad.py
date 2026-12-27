"""FP32 gradient addition with replayable stochastic rounding to BF16."""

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
    def _offsets(index: tl.tensor, shape: tl.tuple, strides: tl.tuple) -> tl.tensor:
        offset = tl.full(index.shape, 0, tl.int64)
        for i in tl.static_range(len(strides) - 1, 0, -1):
            offset += (index % shape[i]) * strides[i]
            index //= shape[i]
        return offset + index * strides[0]

    @triton.jit
    def _accumulate(
        Grad: tl.tensor,
        Out: tl.tensor,
        State: tl.tuple,
        n: tl.tensor,
        shape: tl.tuple,
        grad_strides: tl.tuple,
        out_strides: tl.tuple,
        ADD: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        start = tl.program_id(0).to(tl.int64) * BLOCK
        index = start + tl.arange(0, BLOCK)
        src = _offsets(index, shape, grad_strides)
        dst = _offsets(index, shape, out_strides)
        value = tl.load(Grad + src, index < n, 0).to(tl.float32)
        if ADD:
            value += tl.load(Out + dst, index < n, 0).to(tl.float32)

        first = start // 4 + tl.arange(0, BLOCK // 4)
        words = philox_words(State, first).reshape(BLOCK)
        bits = value.to(tl.uint32, bitcast=True)
        # Increment the truncated magnitude with probability low_bits / 2**16.
        # Both signs share the same encoding, including subnormal magnitudes.
        rounded = (bits >> 16) + ((words >> 16) < (bits & 0xFFFF))
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
        result = rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(Out + dst, result, index < n)

    @triton.jit
    def _pack(
        Grad: tl.tensor,
        Out: tl.tensor,
        State: tl.tuple,
        cols: tl.tensor,
        stride: tl.tensor,
        out_stride: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(1).to(tl.int64)
        # Round the logical row start down to a Philox block. Padding the
        # physical rows must not change the draw assigned to any element.
        base = row * cols
        start = tl.program_id(0).to(tl.int64) * BLOCK
        col = start - base % 4 + tl.arange(0, BLOCK)
        valid = (col >= 0) & (col < cols)
        value = tl.load(Grad + row * stride + col, valid, 0)
        first = base // 4 + start // 4 + tl.arange(0, BLOCK // 4)
        words = philox_words(State, first).reshape(BLOCK)
        bits = value.to(tl.uint32, bitcast=True)
        # Adding 65535 - draw carries into the BF16 bits iff low16 > draw.
        rounded = (bits + ((~words.to(tl.uint32)) >> 16)) >> 16
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
        result = rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(Out + row * out_stride + col, result, valid)


@torch.no_grad()
def pack_bf16(
    grad: Tensor, rounding: RoundingDraws, *, out: Tensor | None = None
) -> Tensor:
    """Pack an FP32 region of the rank-major send buffer, one draw per element."""
    if grad.ndim != 2 or grad.stride(1) != 1 or grad.dtype != torch.float32:
        raise ValueError("expected FP32 gradient rows")
    if out is None:
        out = grad.new_empty(grad.shape, dtype=torch.bfloat16)
    elif (
        out.shape != grad.shape
        or out.dtype != torch.bfloat16
        or out.device != grad.device
        or out.stride(1) != 1
    ):
        raise ValueError("expected matching BF16 output rows")
    if not grad.is_cuda:
        bits = grad.view(torch.int32)
        draws = rounding.uniform(grad.shape)
        rounded = (bits >> 16) + (draws < (bits & 0xFFFF) * (2.0**-16))
        rounded.masked_fill_(grad.isnan(), 0x7FC0)
        return out.copy_(rounded.to(torch.int16).view(torch.bfloat16))

    if triton is None:
        raise RuntimeError("CUDA gradient packing requires Triton")
    if grad.numel():
        with torch.cuda.device(grad.device):
            rows, cols = grad.shape
            pad = 3 if cols % 4 else 0
            _pack[(triton.cdiv(cols + pad, 1024), rows)](
                grad,
                out,
                rounding.kernel_args(grad.device),
                cols,
                grad.stride(0),
                out.stride(0),
                1024,
                num_warps=2,
            )
    return out


@torch.no_grad()
def accumulate_bf16(
    grad: Tensor, previous: Tensor | None, rounding: RoundingDraws
) -> Tensor:
    """Accumulate in logical row order, reusing the previous BF16 buffer."""
    if grad.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected a BF16 or FP32 gradient")
    if previous is not None and (
        previous.dtype != torch.bfloat16
        or previous.shape != grad.shape
        or previous.device != grad.device
    ):
        raise ValueError("expected a matching BF16 accumulation buffer")
    n = grad.numel()
    if previous is None and grad.dtype == torch.bfloat16:
        # A gradient can alias a saved activation or an expanded scalar.
        return grad.clone()
    if previous is None:
        out = torch.empty_like(grad, dtype=torch.bfloat16)
    else:
        # Expanded buffers need a separate destination for each random draw.
        out = previous.clone() if 0 in previous.stride() else previous
    if not n:
        return out
    if not grad.is_cuda:
        value = grad.float()
        if previous is not None:
            value = value + previous.float()
        bits = value.view(torch.int32)
        draws = rounding.uniform(grad.shape)
        rounded = (bits >> 16) + (draws < (bits & 0xFFFF) * (2.0**-16))
        rounded.masked_fill_(value.isnan(), 0x7FC0)
        return out.copy_(rounded.to(torch.int16).view(torch.bfloat16))

    if triton is None:
        raise RuntimeError("CUDA gradient accumulation requires Triton")
    block = 1024
    with torch.cuda.device(grad.device):
        _accumulate[(triton.cdiv(n, block),)](
            grad,
            out,
            rounding.kernel_args(grad.device),
            n,
            tuple(grad.shape)
            if not (grad.is_contiguous() and out.is_contiguous())
            else (),
            (1,) if grad.is_contiguous() else grad.stride(),
            (1,) if out.is_contiguous() else out.stride(),
            ADD=previous is not None,
            BLOCK=block,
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
