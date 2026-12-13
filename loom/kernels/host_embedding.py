"""Read frozen embeddings directly from CUDA-mapped host memory."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _host_embedding(
    Weight: tl.tensor,
    Scales: tl.tensor,
    Indices: tl.tensor,
    Out: tl.tensor,
    count: tl.tensor,
    rows: tl.tensor,
    stride_row: tl.tensor,
    stride_col: tl.tensor,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Indices + i, i < count, -1).to(tl.int64)
    valid = (row >= 0) & (row < rows)
    # Reject invalid IDs before forming a potentially overflowing byte offset.
    row = tl.where(valid, row, 0)
    offset = row[:, None] * stride_row + col[None, :] * stride_col
    mask = valid[:, None] & (col[None, :] < WIDTH)
    value = tl.load(Weight + offset, mask, 0.0)
    if Scales is not None:
        group = row[:, None] * (WIDTH // 32) + col[None, :] // 32
        code = tl.load(Scales + group, mask, 127).to(tl.int32)
        # E8M0 exponent 0 encodes a subnormal FP32, 255 is reserved for NaN.
        bits = tl.where(code == 0, 1 << 22, code << 23)
        scale = tl.where(code == 255, float("nan"), bits.to(tl.float32, bitcast=True))
        value = value.to(tl.float32) * scale
    tl.store(
        Out + i[:, None] * WIDTH + col[None, :],
        value,
        (i[:, None] < count) & (col[None, :] < WIDTH),
    )


def host_embedding(
    weight: Tensor, indices: Tensor, scales: Tensor | None = None
) -> Tensor:
    """Gather pinned BF16 or MXFP8 rows into BF16, zeroing invalid IDs.

    Keep the frozen host table alive and unchanged until the CUDA stream finishes.
    """
    if (
        weight.ndim != 2
        or weight.device.type != "cpu"
        or weight.dtype != (torch.bfloat16 if scales is None else torch.float8_e4m3fn)
        or weight.requires_grad
        or not weight.is_pinned()
    ):
        raise ValueError("Expected a frozen pinned CPU BF16 or MXFP8 embedding matrix")
    if not indices.is_cuda or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected CUDA int32 or int64 indices")
    rows, width = weight.shape
    if scales is not None and (
        width % 32
        or scales.shape != (rows, width // 32)
        or scales.dtype != torch.float8_e8m0fnu
        or scales.device.type != "cpu"
        or not scales.is_contiguous()
        or scales.requires_grad
        or not scales.is_pinned()
    ):
        raise ValueError("Expected frozen pinned E8M0 scales per 32 embedding columns")
    out = torch.empty(
        (*indices.shape, width), dtype=torch.bfloat16, device=indices.device
    )
    if out.numel():
        grid = (triton.cdiv(indices.numel(), 4), triton.cdiv(width, 128))
        with torch.cuda.device(indices.device):
            _host_embedding[grid](
                weight,
                None if scales is None else scales.view(torch.uint8),
                indices.contiguous(),
                out,
                indices.numel(),
                rows,
                *weight.stride(),
                width,
                128,
                num_warps=1,
            )
    return out
