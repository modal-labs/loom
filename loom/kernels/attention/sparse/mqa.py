"""Sparse multi-query attention with separate key and value channels."""

from __future__ import annotations

import torch
from torch import Tensor

from .attention import sparse_attention


def sparse_mqa(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    regions: tuple[tuple[int, int], ...] = (),
    unique: bool = False,
) -> Tensor:
    """[T,H,D] queries, [S,2D] keys and values, and [T,K] absolute row IDs.

    Optional (query count, KV count) pairs describe disjoint packed regions.
    Absolute IDs already encode region boundaries. Set unique=True if each
    valid key occurs at most once in each row.
    Each row selects at least one key. Unused slots at the end contain -1.
    """
    if not q.is_cuda:
        # Keep the reference reduction independent of padding in other rows.
        outputs = []
        for query, ids in zip(q, indices, strict=True):
            k, v = kv[ids[ids >= 0]].float().chunk(2, dim=-1)
            scores = (query.float() @ k.T) * q.size(-1) ** -0.5
            outputs.append(scores.softmax(-1) @ v)
        return torch.stack(outputs).to(q.dtype)
    if kv.size(-1) != 2 * q.size(-1):
        raise ValueError("Expected KV rows with separate key and value channels")
    return sparse_attention(q, kv, indices, None, q.size(-1) ** -0.5, unique=unique)
