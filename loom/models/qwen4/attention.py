"""Qwen4 indexed attention. Select complete groups and keep the causal tail."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

from loom.kernels.attention.cp_gather import GatherKV, query_regions
from loom.kernels.attention.qsa_select import prepare_index, select_groups
from loom.kernels.attention.qsa_sparse import (
    sparse_attention,
    supports_sparse_attention,
)

from ..qwen3_5.attention import Attention as GatedAttention
from ..qwen3_5.attention import rotary_tables

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


type Lengths = tuple[tuple[int, int], ...]


@lru_cache(maxsize=4)
def _group_rotary(
    groups: int, width: int, theta: float, dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    # All indexed layers use the same document-relative group positions.
    return rotary_tables(
        torch.arange(0, 4 * groups, 4, device=device), width, theta, dtype
    )


@torch.no_grad()
def _select(
    indexer: Qwen4ExpTextQSAIndexer,
    q: Tensor,
    k: Tensor,
    rotary_dim: int,
    theta: float,
    lengths: Lengths,
    sparse: bool,
) -> Tensor:
    """Group indices or bits shared by all query heads.

    The indexer is discrete. Pool each document's keys once, then score short
    strips of queries to avoid materializing a sequence-by-sequence matrix.
    """
    assert indexer.token_budget is not None
    budget = indexer.token_budget // 4
    longest = max(n for _, n in lengths)
    words = budget if sparse else (longest + 127) // 128
    flags = q.new_full((q.size(0), words), -1, dtype=torch.int32)
    rotary = _group_rotary(longest // 4, rotary_dim, theta, k.dtype, k.device)
    norm = indexer.k_layernorm
    q_start = k_start = 0
    for nq, nk in lengths:
        groups = nk // 4
        if groups > budget:
            raw = k[k_start : k_start + 4 * groups, None]
            keys = prepare_index(raw, norm.weight, norm.eps, rotary, pool_keys=True)
            select_groups(
                q[q_start : q_start + nq],
                keys.squeeze(1),
                flags[q_start : q_start + nq],
                nk - nq,
                budget,
                indices=sparse,
            )
        q_start += nq
        k_start += nk
    return flags


class Attention(GatedAttention):
    def __init__(self, config: Qwen4ExpTextConfig) -> None:
        super().__init__(config)
        rope = config.rope_parameters
        assert rope is not None and rope["rope_theta"] is not None
        self.theta = rope["rope_theta"]
        self.indexer = Qwen4ExpTextQSAIndexer(config, layer_idx=0)
        if self.indexer.compress_ratio != 4 or self.indexer.index_kv_heads != 1:
            raise ValueError("QSA expects one index key per group of four tokens")

    def forward(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        from loom.kernels.attention.qsa_fa4 import attention

        if cp is not None:
            packed = cp.packed
        width = cp.global_length if cp is not None else x.size(1)
        lengths = packed.physical_lengths if packed else (width,)
        q, k, v, gate = self.project(x, rotary)

        # Test the same global length on every rank, so that the index key
        # travels with K/V in one collective even for a short local prefix.
        index_q = index_k = None
        assert self.indexer.token_budget is not None
        if max(lengths) // 4 > self.indexer.token_budget // 4:
            dim = self.indexer.index_head_dim
            assert dim is not None
            with torch.no_grad():
                proj = self.indexer.index_qk_proj(x)
                raw_q, index_k = proj.split((proj.size(-1) - dim, dim), dim=-1)
                norm = self.indexer.q_layernorm
                index_q = prepare_index(
                    raw_q.flatten(0, 1).unflatten(-1, (-1, dim)),
                    norm.weight,
                    norm.eps,
                    rotary,
                )
        pairs = tuple((n, n) for n in lengths)
        if cp is not None:
            ((span, pairs),) = query_regions(
                cp.contiguous_lengths, cp.group.rank(), "contiguous", lengths, None
            )
            if index_k is not None:
                k = torch.cat((k, index_k.unflatten(-1, (k.size(-2), -1))), dim=-1)
            if torch.is_grad_enabled() and not (k.requires_grad or v.requires_grad):
                # Every CP rank must participate in the reverse exchange.
                k = k.detach().requires_grad_()
            k, v = GatherKV.apply(
                k, v, cp.contiguous_lengths, "contiguous", (span,), cp.group, True
            )
            if index_k is not None:
                k, index_k = k.split(
                    (self.head_dim, k.size(-1) - self.head_dim), dim=-1
                )
                index_k = index_k.flatten(-2)

        sparse = supports_sparse_attention(q, k, self.indexer.token_budget)
        groups = None
        if index_q is not None and index_k is not None:
            groups = _select(
                self.indexer,
                index_q,
                index_k.flatten(0, 1),
                rotary[0].size(-1),
                self.theta,
                pairs * x.size(0),
                sparse,
            )
        if sparse:
            out = sparse_attention(q, k, v, groups, tuple(nk for _, nk in pairs))
        else:
            out = attention(
                q.flatten(0, 1),
                k.flatten(0, 1),
                v.flatten(0, 1),
                pairs * x.size(0),
                groups,
            )
        return self.project_output(out, gate)
