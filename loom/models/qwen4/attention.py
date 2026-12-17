"""Qwen4 indexed attention. Select complete groups and keep the causal tail."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

from loom.hardware import training_gpu_family
from loom.kernels.attention.cp_gather import GatherKV, query_regions
from loom.kernels.attention.qsa.qsa_select import prepare_index, select_groups
from loom.layers.adapter_routing import current_adapter_routing

from ..qwen3_5.attention import Attention as GatedAttention
from ..qwen3_5.attention import rotary_tables

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


type Lengths = tuple[tuple[int, int], ...]


# On B300, sparse and masked FA4 break even around 8K visible keys.
_SPARSE_MIN_KEYS = 8192


def _use_sparse(q: Tensor, k: Tensor, longest: int) -> bool:
    if (
        longest < _SPARSE_MIN_KEYS
        or q.dtype != torch.bfloat16
        or q.size(-1) != 256
        or q.size(-2) != 8 * k.size(-2)
        or training_gpu_family(q.device) != "blackwell"
    ):
        return False
    from loom.kernels.attention.qsa.qsa_sparse import sparse_offsets_fit

    return sparse_offsets_fit(longest, q.size(-2))


def _runs(lengths: Lengths, *, sparse: bool, prefixes: int = 0) -> Iterator[Lengths]:
    """Batch short CP prefixes in FA4 and isolate long indexed runs."""
    start = 0
    for i, (nq, nk) in enumerate(lengths):
        # A neighboring indexed document changes FA4's mask and reduction
        # schedule. Keep each document's own zigzag prefixes together.
        if prefixes and i % prefixes == 0 and i > start:
            yield lengths[start:i]
            start = i
        # With zigzag each document contributes two prefixes. Keep short
        # ones together even if their bottom-right causal offsets differ.
        if nk >= _SPARSE_MIN_KEYS and (sparse or nq != nk):
            if i > start:
                yield lengths[start:i]
            yield lengths[i : i + 1]
            start = i + 1
    if start < len(lengths):
        yield lengths[start:]


def _split(x: Tensor, sizes: list[int]) -> tuple[Tensor, ...]:
    # Splitting once avoids an entire pack's slice-gradient allocation per run.
    return x.split(sizes) if len(sizes) > 1 else (x,)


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
    group_positions: tuple[Tensor, ...] | None = None,
) -> Tensor | None:
    """Selection bits shared by all query heads.

    The indexer is discrete. Pool each document's keys once, then score short
    strips of queries to avoid materializing a sequence-by-sequence matrix.
    """
    assert indexer.token_budget is not None
    budget = indexer.token_budget // 4
    longest = max(n for _, n in lengths)
    # An isolated short run needs only causality. In particular, FA4
    # cannot infer the leading dimension of a one-token [1, 1] mask.
    if longest // 4 <= budget:
        return None
    words = (longest + 127) // 128
    flags = q.new_full((q.size(0), words), -1, dtype=torch.int32)
    norm = indexer.k_layernorm
    q_start = k_start = 0
    for i, (nq, nk) in enumerate(lengths):
        groups = nk // 4
        if groups > budget:
            raw = k[k_start : k_start + 4 * groups, None]
            rotary = (
                _group_rotary(longest // 4, rotary_dim, theta, k.dtype, k.device)
                if group_positions is None
                else rotary_tables(group_positions[i], rotary_dim, theta, k.dtype)
            )
            keys = prepare_index(raw, norm.weight, norm.eps, rotary, pool_keys=True)
            select_groups(
                q[q_start : q_start + nq],
                keys.squeeze(1),
                flags[q_start : q_start + nq],
                nk - nq,
                budget,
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
        sparse = index_q is not None and _use_sparse(q, k, longest)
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

        positions = None
        if image_positions is not None and index_k is not None:
            # Pooled keys use each complete group's first token. A CP rank
            # sees two prefixes of each document, both with the same origin.
            if image_positions.size(-1) < width:
                image_positions = torch.nn.functional.pad(
                    image_positions, (0, width - image_positions.size(-1))
                )
            starts = (
                tuple(lo for (lo, _), _ in regions)
                if regions is not None
                else tuple(accumulate(lengths, initial=0))[:-1]
            )
            positions = tuple(
                image_positions[:, b : b + 1, start : start + nk // 4 * 4 : 4]
                for b in range(x.size(0))
                for start, (_, nk) in zip(starts, pairs, strict=True)
            )
        prefixes = 0
        if (
            current_adapter_routing() is not None
            and torch.are_deterministic_algorithms_enabled()
        ):
            prefixes = len(pairs) // len(lengths)
        pairs *= x.size(0)
        q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)
        if not prefixes and (index_q is None or index_k is None):
            out = attention(q, k, v, pairs, None)
        else:
            runs = tuple(_runs(pairs, sparse=sparse, prefixes=prefixes))
            nq = [sum(n for n, _ in sizes) for sizes in runs]
            nk = [sum(n for _, n in sizes) for sizes in runs]
            offset = 0
            outputs = []
            for sizes, qr, kr, vr, iq, ik in zip(
                runs,
                _split(q, nq),
                _split(k, nk),
                _split(v, nk),
                _split(index_q, nq) if index_q is not None else (None,) * len(runs),
                _split(index_k.flatten(0, 1), nk)
                if index_k is not None
                else (None,) * len(runs),
                strict=True,
            ):
                groups = None
                if iq is not None and ik is not None:
                    groups = _select(
                        self.indexer,
                        iq,
                        ik,
                        rotary[0].size(-1),
                        self.theta,
                        sizes,
                        positions[offset : offset + len(sizes)]
                        if positions is not None
                        else None,
                    )
                offset += len(sizes)
                if (
                    groups is not None
                    and len(sizes) == 1
                    and _use_sparse(qr, kr, kr.size(0))
                ):
                    from loom.kernels.attention.qsa.qsa_sparse import sparse_attention

                    outputs.append(sparse_attention(qr, kr, vr, groups))
                else:
                    outputs.append(attention(qr, kr, vr, sizes, groups))
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return self.project_output(out, gate)
