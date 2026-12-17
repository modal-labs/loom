"""Qwen4 indexed attention. Select complete groups and keep the causal tail."""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

from loom.kernels.attention.cp_gather import GatherKV, query_regions
from loom.kernels.attention.qsa.qsa_select import prepare_index, select_groups

from ..qwen3_5.attention import Attention as GatedAttention
from ..qwen3_5.attention import rotary_tables

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


type Lengths = tuple[tuple[int, int], ...]


@lru_cache(maxsize=16)
def _group_rows(
    lengths: Lengths, origins: tuple[int, ...] | None, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Pool only complete groups, resetting the four-token stride at each prefix."""
    tokens = np.array([nk for _, nk in lengths])
    groups = tokens // 4
    starts = np.cumsum(tokens) - tokens
    local = 4 * (
        np.arange(groups.sum()) - np.repeat(np.cumsum(groups) - groups, groups)
    )
    rows = (local + np.repeat(starts, groups))[:, None] + np.arange(4)
    positions = local if origins is None else local + np.repeat(origins, groups)
    return (
        torch.from_numpy(rows.ravel()).to(device, non_blocking=True),
        torch.from_numpy(positions).to(device, non_blocking=True),
    )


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
        image_positions: Tensor | None = None,
    ) -> Tensor:
        from loom.kernels.attention.qsa.qsa_fa4 import attention

        if cp is not None:
            packed = cp.packed
        width = cp.global_length if cp is not None else x.size(1)
        lengths = packed.physical_lengths if packed else (width,)
        q, k, v, gate = self.project(x, rotary)

        # Test the same global length on every rank, so that the index key
        # travels with K/V in one collective even for a short local prefix.
        index_q = index_k = None
        assert self.indexer.token_budget is not None
        longest = max(lengths)
        if longest // 4 > self.indexer.token_budget // 4:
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
        regions = None
        if cp is not None and cp.group.size() > 1:
            regions = query_regions(
                cp.widths, cp.group.rank(), cp.sequence_layout, lengths, None
            )
            pairs = tuple(pair for _, runs in regions for pair in runs)
            if index_k is not None:
                k = torch.cat((k, index_k.unflatten(-1, (k.size(-2), -1))), dim=-1)
            if torch.is_grad_enabled() and not (k.requires_grad or v.requires_grad):
                # Every CP rank must participate in the reverse exchange.
                k = k.detach().requires_grad_()
            # The packed path copies each document's two visible prefixes
            # straight from the all-gather into varlen FA4 order.
            views = GatherKV.apply(
                k,
                v,
                cp.widths,
                cp.sequence_layout,
                tuple(span for span, _ in regions),
                cp.group,
                True,
                lengths if len(regions) > 1 and x.size(0) == 1 else None,
            )
            if len(views) == 2:
                k, v = views
            else:
                # Multiple unpacked rows share the same two query ranges.
                k = torch.cat(views[::2], dim=1)
                v = torch.cat(views[1::2], dim=1)
            if index_k is not None:
                k, index_k = k.split(
                    (self.head_dim, k.size(-1) - self.head_dim), dim=-1
                )
                index_k = index_k.flatten(-2)

        origins = None
        if image_positions is not None and index_k is not None:
            # The pooled key uses its first token's original 3D position.
            if image_positions.size(-1) < width:
                image_positions = torch.nn.functional.pad(
                    image_positions, (0, width - image_positions.size(-1))
                )
            starts = (
                tuple(
                    lo + offset
                    for (lo, _), runs in regions
                    for offset in tuple(accumulate((nk for _, nk in runs), initial=0))[
                        :-1
                    ]
                )
                if regions is not None
                else tuple(accumulate(lengths, initial=0))[:-1]
            )
            origins = tuple(
                b * image_positions.size(-1) + start
                for b in range(x.size(0))
                for start in starts
            )
        pairs *= x.size(0)
        flags = None
        longest = max(n for _, n in pairs)
        budget = self.indexer.token_budget // 4
        if index_q is not None and index_k is not None and longest // 4 > budget:
            # The indexer is discrete. K and the index keys shared the CP
            # gather, so drop the gather's autograd history before selection.
            with torch.no_grad():
                rows, positions = _group_rows(pairs, origins, x.device)
                if image_positions is not None:
                    positions = image_positions.flatten(1).index_select(1, positions)[
                        :, None
                    ]
                table = rotary_tables(
                    positions, rotary[0].size(-1), self.theta, index_k.dtype
                )
                norm = self.indexer.k_layernorm
                raw = index_k.flatten(0, 1).index_select(0, rows)[:, None]
                keys = prepare_index(raw, norm.weight, norm.eps, table, pool_keys=True)
                flags = q.new_full(
                    (index_q.size(0), (longest + 127) // 128), -1, dtype=torch.int32
                )
                select_groups(index_q, keys.squeeze(1), flags, pairs, budget)

        out = attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), pairs, flags)
        return self.project_output(out, gate)
