"""Qwen4 indexed attention. Select complete groups and keep the causal tail."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextQSAIndexer,
    apply_rotary_pos_emb,
)

from loom.kernels.attention.cp_gather import GatherKV, query_regions
from loom.kernels.attention.qsa_select import select_groups
from loom.kernels.attention.qsa_sparse import sparse_attention

from ..qwen3_5.attention import Attention as GatedAttention
from ..qwen3_5.attention import rotary_tables

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


type Lengths = tuple[tuple[int, int], ...]


def _runs(lengths: Lengths) -> Iterator[tuple[Lengths, bool]]:
    """Keep consecutive short documents together in one FA4 launch."""
    start = 0
    for i, (nq, nk) in enumerate(lengths):
        # Cost of the dense tiles depends on visible keys per query,
        # including the prefix imported from earlier CP ranks.
        if nk - nq // 2 >= 32768:
            if i > start:
                yield lengths[start:i], False
            yield lengths[i : i + 1], True
            start = i + 1
    if start < len(lengths):
        yield lengths[start:], False


def _split(x: Tensor, sizes: list[int]) -> tuple[Tensor, ...]:
    # Splitting once avoids an entire pack's slice-gradient allocation per run.
    return x.split(sizes) if len(sizes) > 1 else (x,)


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
    words = budget + 1 if sparse else (longest + 127) // 128
    flags = q.new_full((q.size(0), words), -1, dtype=torch.int32)
    all_ids = torch.arange(longest // 4, device=q.device)
    cos, sin = rotary_tables(all_ids * 4, rotary_dim, theta, k.dtype)
    q_start = k_start = 0
    for nq, nk in lengths:
        groups = nk // 4
        if groups > budget:
            raw = k[k_start : k_start + 4 * groups].view(groups, 4, -1)
            pooled = indexer.k_layernorm(raw.float().mean(1).to(k.dtype))
            keys = apply_rotary_pos_emb(
                pooled.unsqueeze(1), cos=cos[:groups], sin=sin[:groups]
            ).squeeze(1)
            select_groups(
                q[q_start : q_start + nq],
                keys,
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
        cos, sin = rotary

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
                normalized = self.indexer.q_layernorm(raw_q.unflatten(-1, (-1, dim)))
                index_q = apply_rotary_pos_emb(
                    normalized, cos=cos, sin=sin, unsqueeze_dim=2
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

        pairs *= x.size(0)
        q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)
        if index_q is None or index_k is None:
            out = attention(q, k, v, pairs, None)
        else:
            runs = tuple(_runs(pairs))
            nq = [sum(n for n, _ in sizes) for sizes, _ in runs]
            nk = [sum(n for _, n in sizes) for sizes, _ in runs]
            outputs = []
            for (sizes, sparse), qr, kr, vr, iq, ik in zip(
                runs,
                _split(q, nq),
                _split(k, nk),
                _split(v, nk),
                _split(index_q.flatten(0, 1), nq),
                _split(index_k.flatten(0, 1), nk),
                strict=True,
            ):
                groups = _select(
                    self.indexer, iq, ik, cos.size(-1), self.theta, sizes, sparse
                )
                if sparse:
                    outputs.append(sparse_attention(qr, kr, vr, groups))
                else:
                    outputs.append(attention(qr, kr, vr, sizes, groups))
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return self.o_proj((out.view_as(gate) * gate.sigmoid()).flatten(-2))
