"""Read frozen embeddings directly from CUDA-mapped host memory."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _host_embedding(
    Weight: tl.tensor,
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
    value = tl.load(Weight + offset, valid[:, None] & (col[None, :] < WIDTH), 0)
    tl.store(
        Out + i[:, None] * WIDTH + col[None, :],
        value,
        (i[:, None] < count) & (col[None, :] < WIDTH),
    )


def host_embedding(weight: Tensor, indices: Tensor) -> Tensor:
    """Gather pinned BF16 rows onto the indices' device, zeroing invalid IDs.

    Keep the frozen host table alive and unchanged until the CUDA stream finishes.
    """
    if (
        weight.ndim != 2
        or weight.device.type != "cpu"
        or weight.dtype != torch.bfloat16
        or weight.requires_grad
        or not weight.is_pinned()
    ):
        raise ValueError("Expected a frozen pinned CPU BF16 embedding matrix")
    if not indices.is_cuda or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected CUDA int32 or int64 indices")
    rows, width = weight.shape
    out = torch.empty(
        (*indices.shape, width), dtype=weight.dtype, device=indices.device
    )
    if out.numel():
        grid = (triton.cdiv(indices.numel(), 4), triton.cdiv(width, 128))
        with torch.cuda.device(indices.device):
            _host_embedding[grid](
                weight,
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
