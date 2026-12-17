"""Accumulate packed LoRA gradients in the same order as separate backwards."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _ordered_sum(
    X: tl.tensor, Out: tl.tensor, n: tl.tensor, count: tl.tensor, BLOCK: tl.constexpr
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.load(X + i, i < n, 0.0)
    for j in range(1, count):
        total += tl.load(X + tl.cast(j, tl.int64) * n + i, i < n, 0.0)
    tl.store(Out + i, total, i < n)


def ordered_sum(parts: tuple[Tensor, ...]) -> Tensor:
    """One copy and one ordered FP32 reduction, independent of document count."""
    rows = torch.stack(parts)
    out = torch.empty_like(rows[0])
    n = out.numel()
    with torch.cuda.device(rows.device):
        _ordered_sum[(triton.cdiv(n, 512),)](rows, out, n, len(parts), 512)
    return out
