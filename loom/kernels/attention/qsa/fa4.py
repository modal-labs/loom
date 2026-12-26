"""FlashAttention-4 fallback for Qwen sparse attention."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from flash_attn.cute import flash_attn_varlen_func
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch import Tensor

from ..fa4 import _offsets


@cute.jit
def _mask(
    scores: cute.TensorSSA,
    b: cute.TensorSSA,
    h: cute.TensorSSA,
    q_idx: cute.TensorSSA,
    kv_idx: cute.TensorSSA,
    seqlen_info: SeqlenInfoQK,
    aux_tensors: list[cute.Tensor],
) -> cute.TensorSSA:
    # Query rows span the entire pack. Bits are relative to each document's
    # first key. FA4's causal mask removes the future part of the final group.
    flags = aux_tensors[0]
    row = min(seqlen_info.offset_q + q_idx[0], flags.shape[0] - 1)
    group = kv_idx[0] >> 2
    word = flags[cutlass.Int64(row), min(group >> 5, flags.shape[1] - 1)]
    keep = (word >> (group & 31)) & 1
    bias = -cutlass.Float32.inf if keep == 0 else cutlass.Float32(0.0)
    return scores + bias


@cute.jit
def _backward(
    grad: cute.TensorSSA,
    scores: cute.TensorSSA,
    b: cute.TensorSSA,
    h: cute.TensorSSA,
    q_idx: cute.TensorSSA,
    kv_idx: cute.TensorSSA,
    seqlen_info: SeqlenInfoQK,
    aux_tensors: list[cute.Tensor],
) -> cute.TensorSSA:
    # Additive bias has unit derivative. Masked probabilities are already zero.
    return grad


def fa4_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lengths: tuple[tuple[int, int], ...],
    flags: Tensor | None,
) -> Tensor:
    q_lengths, k_lengths = zip(*lengths, strict=True)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        causal=True,
        deterministic=True,
        num_splits=1,
        pack_gqa=False,
        score_mod=_mask if flags is not None else None,
        score_mod_bwd=_backward if flags is not None else None,
        aux_tensors=[flags] if flags is not None else None,
        cu_seqlens_q=_offsets(q_lengths, q.device),
        cu_seqlens_k=_offsets(k_lengths, q.device),
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
    )[0]
