"""Packed cuDNN QSA. Each CP rank owns the trailing queries of its KV span."""

from __future__ import annotations

import torch
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx
from .fa4 import _offsets


def supports_sparse_attention(q: Tensor, k: Tensor, token_budget: int) -> bool:
    # cuDNN addresses the query-shaped backward workspace with int32 offsets.
    return (
        token_budget == 2048
        and q.size(-1) == 256
        and (q.size(-2), k.size(-2)) in ((6, 1), (8, 1), (12, 1), (16, 2), (24, 2))
        and k.size(1) * q.size(-2) * q.size(-1) < 2**31
        and training_gpu_family(q.device) == "blackwell"
    )


@torch.compile(fullgraph=True, dynamic=True)
def _token_ids(groups: Tensor, keys: int, cu: Tensor | None) -> Tensor:
    """Expand document-local groups to absolute token IDs in causal_topk order."""
    pos = torch.arange(
        keys - groups.size(0), keys, device=groups.device, dtype=torch.int32
    )
    start = (
        torch.zeros_like(pos)
        if cu is None
        else cu[torch.searchsorted(cu, pos, right=True) - 1]
    )
    complete = (pos - start + 1) // 4
    col = torch.arange(512, device=groups.device, dtype=torch.int32)
    # Before the budget fills, every complete group is visible. The last
    # four entries are reserved for the incomplete group even on short rows.
    selected = torch.where(complete[:, None] <= 512, col, groups)
    selected = torch.where(col < complete[:, None], selected, -1)
    blocks = torch.cat((selected, complete[:, None]), dim=1)
    offsets = torch.arange(4, device=groups.device, dtype=torch.int32)
    ids = (start[:, None] + 4 * blocks)[:, :, None] + offsets
    return torch.where(
        (blocks[:, :, None] >= 0) & (ids <= pos[:, None, None]), ids, -1
    ).flatten(1)


class _Context(
    FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]
):
    max_keys: int


class _SparseAttention(Function):
    @staticmethod
    def forward(
        ctx: _Context,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        groups: Tensor,
        lengths: tuple[int, ...],
    ) -> Tensor:
        from cudnn.ops import qsa_indexed_forward

        cu = _offsets(lengths, q.device) if len(lengths) > 1 else None
        out, out_fp32, lse = qsa_indexed_forward(
            q, k, v, _token_ids(groups, k.size(0), cu)
        )
        # Backward needs the unrounded output. Re-expand group IDs there to
        # avoid retaining 2,052 int32 token IDs per query across layers.
        ctx.save_for_backward(q, k, v, groups, out_fp32, lse, cu)
        ctx.max_keys = max(lengths)
        return out

    @staticmethod
    def backward(
        ctx: _Context, dout: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None, None]:
        from cudnn.ops import qsa_indexed_backward

        q, k, v, groups, out_fp32, lse, cu = ctx.saved_tensors
        dq, dk, dv = qsa_indexed_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out_fp32,
            lse,
            _token_ids(groups, k.size(0), cu),
            selection_mode="causal_topk",
            cu_seqlens=cu,
            max_seq_len=ctx.max_keys,
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        return dq, dk, dv, None, None


def sparse_attention(
    q: Tensor, k: Tensor, v: Tensor, groups: Tensor | None, lengths: tuple[int, ...]
) -> Tensor:
    """Run each packed batch row separately so each can have its own CP prefix."""
    if groups is None:
        groups = q.new_zeros((), dtype=torch.int32).expand(q.size(0) * q.size(1), 512)
    outputs = [
        _SparseAttention.apply(
            qi.contiguous(), ki.contiguous(), vi.contiguous(), ids, lengths
        )
        for qi, ki, vi, ids in zip(q, k, v, groups.split(q.size(1)), strict=True)
    ]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
