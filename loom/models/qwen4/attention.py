"""Qwen4 indexed attention. Select complete groups and keep the causal tail."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from functools import lru_cache
from itertools import pairwise
from math import isqrt
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

from loom.hardware import training_gpu_family
from loom.kernels.attention.cp_exchange import Repartition
from loom.kernels.attention.cp_gather import GatherKV, query_regions
from loom.kernels.attention.qsa_select import prepare_index, select_groups

from ..qwen3_5.attention import Attention as GatedAttention
from ..qwen3_5.attention import rotary_tables

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


type Lengths = tuple[tuple[int, int], ...]


# On B300, sparse and masked FA4 break even around 8K visible keys.
_SPARSE_MIN_KEYS = 8192


@lru_cache
def _blackwell(
    device: torch.device, group: torch.distributed.ProcessGroup | None
) -> bool:
    # Unequal all-to-all splits must agree even on a mixed CP group.
    supported = training_gpu_family(device) == "blackwell"
    if group is None:
        return supported
    flag = torch.tensor(int(supported), device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _use_sparse(q: Tensor, k: Tensor, longest: int, cp: ContextShard | None) -> bool:
    # Use global document lengths for CP planning, never local shard sizes.
    if (
        longest < _SPARSE_MIN_KEYS
        or q.dtype != torch.bfloat16
        or q.size(-1) != 256
        or q.size(-2) != 8 * k.size(-2)
        or not _blackwell(q.device, cp.group if cp is not None else None)
    ):
        return False
    from loom.kernels.attention.qsa_sparse import sparse_offsets_fit

    return sparse_offsets_fit(longest, q.size(-2))


@lru_cache(maxsize=128)
def _query_widths(
    documents: tuple[int, ...], widths: tuple[int, ...], *, sparse: bool = False
) -> tuple[int, ...]:
    """Balance indexed attention work while leaving token ownership unchanged."""
    # For small shards the extra query and output exchanges cost more than
    # the imbalance. Keep the original layout and still use sparse attention.
    if len(widths) == 1 or (sparse and sum(widths) < len(widths) * _SPARSE_MIN_KEYS):
        return widths
    # B300 FA4 time scales with twice the causal pairs plus a per-key cost.
    # A prefix of x queries costs x² + k*x. Its suffix still reads all n
    # keys, costing n² - x² + k*n. Charge half the extra prefix read at a cut.
    k = 3072

    # Beyond the crossover, selected pages grow more slowly than the
    # causal prefix. B300 sweeps including selection and backward fit
    # an effective key count proportional to the square root of length.
    def cost(n: int) -> int:
        keys = isqrt(n * _SPARSE_MIN_KEYS) if sparse and n > _SPARSE_MIN_KEYS else n
        return n * (keys + k)

    costs = tuple(map(cost, documents))
    work = sum(costs)
    size, world = sum(widths), len(widths)
    cuts = [0]
    offset = prior = i = 0
    for rank in range(1, world):
        target = work * rank // world - prior
        while target > costs[i]:
            target -= costs[i]
            prior += costs[i]
            offset += documents[i]
            i += 1
        n = documents[i]
        if sparse and n >= _SPARSE_MIN_KEYS:
            prefix = bisect_left(range(n + 1), target, key=cost)
        else:
            prefix = min(n, isqrt(target + (k // 4) ** 2) - k // 4)
        cuts.append(max(cuts[-1] + 1, min(offset + prefix, size - world + rank)))
    cuts.append(size)
    return tuple(b - a for a, b in pairwise(cuts))


def _runs(lengths: Lengths, *, sparse: bool) -> Iterator[Lengths]:
    """Isolate sparse documents and CP suffixes, batching the rest in FA4."""
    start = 0
    for i, (nq, nk) in enumerate(lengths):
        # A split document has a different causal offset. Isolate it so
        # fixed-length FA4 can skip its unused backward tiles.
        if nq != nk or (sparse and nk >= _SPARSE_MIN_KEYS):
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
        sparse = index_q is not None and _use_sparse(q, k, longest, cp)
        widths = None
        if cp is not None:
            original = cp.contiguous_lengths
            widths = (
                original
                if index_q is None
                else _query_widths(lengths, original, sparse=sparse)
            )
            if widths != original:
                assert index_q is not None
                if torch.is_grad_enabled() and not q.requires_grad:
                    q = q.detach().requires_grad_()
                q = Repartition.apply(q, original, widths, cp.group)
                index_q = (
                    Repartition.apply(
                        index_q.unflatten(0, x.shape[:2]), original, widths, cp.group
                    )
                    .flatten(0, 1)
                    .contiguous()
                )
            ((span, pairs),) = query_regions(
                widths, cp.group.rank(), "contiguous", lengths, None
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
            runs = tuple(_runs(pairs, sparse=sparse))
            nq = [sum(n for n, _ in sizes) for sizes in runs]
            nk = [sum(n for _, n in sizes) for sizes in runs]
            outputs = []
            for sizes, qr, kr, vr, iq, ik in zip(
                runs,
                _split(q, nq),
                _split(k, nk),
                _split(v, nk),
                _split(index_q, nq),
                _split(index_k.flatten(0, 1), nk),
                strict=True,
            ):
                groups = _select(
                    self.indexer, iq, ik, rotary[0].size(-1), self.theta, sizes
                )
                if (
                    sparse
                    and groups is not None
                    and len(sizes) == 1
                    and kr.size(0) >= _SPARSE_MIN_KEYS
                ):
                    from loom.kernels.attention.qsa_sparse import sparse_attention

                    outputs.append(sparse_attention(qr, kr, vr, groups))
                else:
                    outputs.append(attention(qr, kr, vr, sizes, groups))
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        if cp is not None and widths != cp.contiguous_lengths:
            out = Repartition.apply(
                out.unflatten(0, (x.size(0), -1)),
                widths,
                cp.contiguous_lengths,
                cp.group,
            )
        return self.project_output(out, gate)
