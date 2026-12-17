"""Deterministic indexed backward for packed Blackwell sparse attention."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import triton
import triton.language as tl
from flash_attn.cute import flash_attn_varlen_func
from torch import Tensor

from ...autograd import Function, FunctionCtx
from .qsa_dkv import dkv
from .qsa_dq import dq
from .qsa_paged import compact_pages

type Lengths = tuple[tuple[int, int], ...]


@triton.jit
def _row_dot(out: tl.tensor, do: tl.tensor, delta: tl.tensor) -> None:
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    idx = row[:, None] * 256 + tl.arange(0, 256)[None, :]
    a = tl.load(out + idx).to(tl.float32)
    b = tl.load(do + idx).to(tl.float32)
    tl.store(delta + row, tl.sum(a * b, 1))


@lru_cache(maxsize=16)
def _tiles(lengths: Lengths, device: torch.device) -> tuple[Tensor, Tensor]:
    """Tile the whole pack while resetting selection bits at each CP prefix."""
    queries, keys = [], []
    query = key = 0
    for nq, nk in lengths:
        # Each dQ tile needs its packed bounds and local causal diagonal.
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


class IndexedQSA(Function):
    """Keep the FA4 forward and invert the selection mask for deterministic backward."""

    @staticmethod
    def forward(
        ctx: _Context,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        flags: Tensor,
        lengths: Lengths,
        options: dict[str, Any],
    ) -> Tensor:
        out, lse = flash_attn_varlen_func(q, k, v, **options, return_lse=True)
        ctx.lengths = lengths
        ctx.save_for_backward(q, k, v, flags, out, lse)
        return out

    @staticmethod
    def backward(
        ctx: _Context, do: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
        q, k, v, flags, out, lse = ctx.saved_tensors
        q, k, v, do = q.contiguous(), k.contiguous(), v.contiguous(), do.contiguous()
        queries, keys = _tiles(ctx.lengths, q.device)
        lse = lse.T.contiguous() * 1.4426950408889634
        delta = torch.empty_like(lse)
        _row_dot[(delta.numel() // 8,)](out, do, delta, num_warps=2)
        # Compact the mask only for dQ. dKV inverts the original mask.
        grad_q = dq(q, k, v, do, lse, delta, queries, *compact_pages(flags, queries))
        max_q = max(nq for nq, _ in ctx.lengths)
        grad_k, grad_v = dkv(q, k, v, do, lse, delta, flags, keys, max_q)
        return grad_q, grad_k, grad_v, None, None, None


def sparse_offsets_fit(lengths: Lengths, query_heads: int, words: int) -> bool:
    """Bound 32-bit activation and page offsets for the entire pack."""
    tiles = sum((nq + 15) // 16 for nq, _ in lengths)
    queries = sum(nq for nq, _ in lengths)
    keys = sum(nk for _, nk in lengths)
    return (
        max(
            queries * query_heads * 256,
            keys * (query_heads // 8) * 256,
            tiles * (words + 1) * 32,
        )
        < 2**31
    )
