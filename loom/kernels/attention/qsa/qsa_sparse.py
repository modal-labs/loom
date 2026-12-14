"""Blackwell sparse attention on one document or CP suffix."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from loom.hardware import training_gpu_family

from ...autograd import Function, FunctionCtx
from .qsa_dkv import dkv
from .qsa_dq import dq
from .qsa_paged import compact_pages, paged_forward


@triton.jit
def _row_dot(out: tl.tensor, do: tl.tensor, delta: tl.tensor) -> None:
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    idx = row[:, None] * 256 + tl.arange(0, 256)[None, :]
    a = tl.load(out + idx).to(tl.float32)
    b = tl.load(do + idx).to(tl.float32)
    tl.store(delta + row, tl.sum(a * b, 1))


type _Context = FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


class _Sparse(Function):
    @staticmethod
    def forward(
        ctx: _Context, q: Tensor, k: Tensor, v: Tensor, flags: Tensor
    ) -> Tensor:
        out, lse = paged_forward(q, k, v, flags)
        ctx.save_for_backward(q, k, v, flags, out, lse)
        return out

    @staticmethod
    def backward(ctx: _Context, do: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
        q, k, v, flags, out, lse = ctx.saved_tensors
        do = do.contiguous()
        delta = torch.empty_like(lse)
        _row_dot[(delta.numel() // 8,)](out, do, delta, num_warps=2)
        # Rebuild the compact page table in backward to avoid saving a second
        # mask and page IDs for every indexed layer.
        grad_q = dq(
            q, k, v, do, lse, delta, *compact_pages(flags, k.size(0) - q.size(0))
        )
        grad_k, grad_v = dkv(q, k, v, do, lse, delta, flags)
        return grad_q, grad_k, grad_v, None


def sparse_offsets_fit(tokens: int, query_heads: int) -> bool:
    """Bound 32-bit activation and page offsets for any suffix of a document."""
    # Each 16-query tile reserves 32 page IDs per mask word. Padding
    # the last tile can extend its visible key range by up to 15.
    tiles = (tokens + 15) // 16
    words = (tokens + 15 + 127) // 128
    return max(tokens * query_heads * 256, tiles * words * 32) < 2**31


def sparse_attention(q: Tensor, k: Tensor, v: Tensor, flags: Tensor) -> Tensor:
    """Attend to selected four-key groups with a bottom-right causal mask.

    Expects [tokens, heads, 256] BF16 tensors with eight query heads per
    KV head. Bit g of each row selects keys [4g, 4g+4). Each row must
    include at least one visible key. The index selection is discrete.
    """
    nq, nk = q.size(0), k.size(0)
    if (
        q.ndim != 3
        or k.ndim != 3
        or k.shape != v.shape
        or q.shape[1:] != (8 * k.size(1), 256)
        or k.size(-1) != 256
        or not 0 < nq <= nk
        or k.size(1) == 0
        or q.dtype != torch.bfloat16
        or q.dtype != k.dtype
        or k.dtype != v.dtype
        or flags.ndim != 2
        or flags.size(0) != nq
        or flags.size(1) < (nk + 127) // 128
        or flags.dtype != torch.int32
        or any(t.device != q.device for t in (k, v, flags))
    ):
        raise ValueError(
            "Expected BF16 Q/K/V with 8:1 GQA, head dimension 256 and a per-query int32 group mask"
        )
    if training_gpu_family(q.device) != "blackwell":
        raise ValueError("Sparse QSA requires SM100 or SM103")
    # CTA offsets into activations and the page table are 32-bit. The
    # FP32 partial gradients and inverse indices use 64-bit addressing.
    if not sparse_offsets_fit(nk, q.size(1)) or flags.numel() >= 2**31:
        raise ValueError("Indexed attention exceeds 32-bit offsets")
    return _Sparse.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), flags.contiguous()
    )
