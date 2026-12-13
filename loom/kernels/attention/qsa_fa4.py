"""Masked FlashAttention-4 for devices without cuDNN QSA support."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch import Tensor

from .fa4 import _offsets


@cute.jit
def _scalar_mask(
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
    word = flags[row, min(group >> 5, flags.shape[1] - 1)]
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


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lengths: tuple[tuple[int, int], ...],
    flags: Tensor | None,
) -> Tensor:
    options: dict[str, Any] = dict(
        causal=True,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        pack_gqa=False,
        score_mod=_scalar_mask if flags is not None else None,
        score_mod_bwd=_backward if flags is not None else None,
        aux_tensors=[flags] if flags is not None else None,
    )
    if len(lengths) == 1:
        return flash_attn_func(q[None], k[None], v[None], **options)[0][0]
    q_lengths, k_lengths = zip(*lengths, strict=True)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=_offsets(q_lengths, q.device),
        cu_seqlens_k=_offsets(k_lengths, q.device),
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
        **options,
    )[0]
