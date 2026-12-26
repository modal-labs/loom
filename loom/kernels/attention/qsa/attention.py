"""Dispatch and autograd for packed Qwen sparse attention."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from loom.hardware import training_gpu_family

from ...autograd import Function, FunctionCtx
from ..sparse.triton_backward import softmax_delta
from .fa4 import fa4_attention
from .paged import compact_pages

type Lengths = tuple[tuple[int, int], ...]


def qwen_sparse_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lengths: Lengths,
    flags: Tensor | None,
    *,
    budget: int,
) -> Tensor:
    """The budget bounds the number of selected complete four-token pages per query."""
    if budget < 0:
        raise ValueError("QSA selection budget must be nonnegative")
    # Use the same forward with and without autograd, including during
    # activation checkpoint replay.
    if (
        training_gpu_family(q.device) == "blackwell"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.size(1) == 8 * k.size(1)
        and q.size(-1) == k.size(-1) == v.size(-1) == 256
    ):
        longest = max(nk for _, nk in lengths)
        # A partial causal page can follow the selected complete pages.
        capacity = min(budget + 1, (longest + 3) // 4)
        if flags is None:
            # A dense prefix uses the same reduction order whether it is
            # decoded alone or packed alongside sparsely masked queries.
            words = (longest + 127) // 128
            flags = q.new_full((len(q), words), -1, dtype=torch.int32)
        elif flags.stride(1) != 1:
            # Page compaction and the inverse index both scan adjacent words.
            flags = flags.contiguous()
        return IndexedQSA.apply(q, k, v, flags, lengths, capacity)
    return fa4_attention(q, k, v, lengths, flags)


@lru_cache(maxsize=16)
def _tiles(lengths: Lengths, device: torch.device) -> tuple[Tensor, Tensor]:
    """Tile the whole pack while resetting selection bits at each CP prefix."""
    queries, keys = [], []
    query = key = 0
    for nq, nk in lengths:
        # Each query tile needs its packed bounds and local causal diagonal.
        queries.extend(
            (query + i, query + nq, key, nk - nq + i) for i in range(0, nq, 16)
        )
        # dKV reads 64-key tiles, which can end with a partial group.
        keys.extend((query, nq, key, nk, i) for i in range(0, nk, 64))
        query += nq
        key += nk
    return (
        torch.tensor(queries, dtype=torch.int32, device="cpu").to(
            device, non_blocking=True
        ),
        torch.tensor(keys, dtype=torch.int32, device="cpu").to(
            device, non_blocking=True
        ),
    )


class _Context(FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]):
    lengths: Lengths
    capacity: int


class IndexedQSA(Function):
    """Gather pages for forward and dQ, then invert the mask for dKV."""

    @staticmethod
    def forward(
        ctx: _Context,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        flags: Tensor,
        lengths: Lengths,
        capacity: int,
    ) -> Tensor:
        from .sm100_forward import indexed_forward

        queries, _ = _tiles(lengths, q.device)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        pages = compact_pages(flags, queries, pages_per_fragment=4)
        indexed_forward(q, k, v, out, lse, queries, *pages)
        ctx.lengths = lengths
        ctx.capacity = capacity
        ctx.save_for_backward(q, k, v, flags, out, lse)
        return out

    @staticmethod
    def backward(
        ctx: _Context, do: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
        from .sm100_dkv import dkv
        from .sm100_dq import dq

        q, k, v, flags, out, lse = ctx.saved_tensors
        q, do = q.contiguous(), do.contiguous()
        queries, keys = _tiles(ctx.lengths, q.device)
        delta = torch.empty_like(lse)
        softmax_delta[(delta.numel() // 8,)](out, do, delta, out.size(-1), num_warps=2)
        # Only backward can compact individual pages across reduction boundaries.
        grad_q, cache = dq(
            q,
            k.contiguous(),
            v.contiguous(),
            do,
            lse,
            delta,
            queries,
            *compact_pages(flags, queries, pages_per_fragment=1),
            capacity=ctx.capacity,
        )
        max_q = max(nq for nq, _ in ctx.lengths)
        grad_k, grad_v = dkv(q, do, cache, flags, keys, max_q, len(k))
        return grad_q, grad_k, grad_v, None, None, None
