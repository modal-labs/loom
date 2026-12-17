"""Multi-head latent attention with optional document-local sparse indexing."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..flops import FlopBatch, FlopCount
from ..kernels.attention.cp_attention import context_parallel_attention
from ..kernels.attention.cp_gather import GatherKV, query_regions
from ..kernels.attention.mla_pack import pack_mla_kv
from ..kernels.attention.sparse_mla.latent_rope import latent_rope
from ..kernels.attention.sparse_mla.mla_indexer import select_indices
from ..kernels.attention.sparse_mla.sparse_mla import project_heads, sparse_mla
from ..parallelism import ContextLayout, context_documents
from .adapter_routing import current_adapter_routing
from .linear import Linear, linear_flops

if TYPE_CHECKING:
    from ..engine import PackedDocuments
    from ..parallelism import ContextShard


class MLAConfig(Protocol):
    @property
    def hidden_size(self) -> int: ...
    @property
    def num_attention_heads(self) -> int: ...
    @property
    def q_lora_rank(self) -> int: ...
    @property
    def kv_lora_rank(self) -> int: ...
    @property
    def qk_nope_head_dim(self) -> int: ...
    @property
    def qk_rope_head_dim(self) -> int: ...
    @property
    def v_head_dim(self) -> int: ...
    @property
    def index_n_heads(self) -> int: ...
    @property
    def index_head_dim(self) -> int: ...
    @property
    def index_topk(self) -> int: ...


def _shared(config: MLAConfig, layer: int) -> bool:
    kinds = getattr(config, "indexer_types", None)
    return kinds is not None and kinds[layer] == "shared"


@lru_cache(maxsize=32)
def _frequencies(
    device: torch.device,
    width: int,
    theta: float,
    factor: float,
    original: int,
    beta_fast: float,
    beta_slow: float,
) -> Tensor:
    pairs = torch.arange(width // 2, device=device, dtype=torch.float32)
    base = theta ** (2 * pairs / width)
    if factor == 1:
        return 1.0 / base

    # YaRN keeps the fastest pairs unchanged and stretches the slowest ones.
    def boundary(turns: float) -> float:
        return width * math.log(original / (math.tau * turns)) / (2 * math.log(theta))

    low = max(0, math.floor(boundary(beta_fast)))
    high = min(width - 1, math.ceil(boundary(beta_slow)))
    keep = 1 - ((pairs - low) / max(high - low, 0.001)).clamp(0, 1)
    return (1.0 / (factor * base)) * (1 - keep) + (1.0 / base) * keep


def _index_rope(t: Tensor, table: Tensor | None) -> Tensor:
    # Index queries and keys put rotary channels first. Permute both the
    # same way to let the latent kernel rotate their trailing channels.
    if table is None:
        return t
    return latent_rope(t.roll(-table.size(1), -1), table)


def _expand_pools(ids: Tensor, pool: int, start: int) -> Tensor:
    """Expand selected pools and append the visible tokens in the open pool."""
    steps = torch.arange(pool, device=ids.device, dtype=torch.int32)
    expanded = ids[..., None] * pool + steps
    lengths = torch.arange(
        start + 1, start + 1 + len(ids), device=ids.device, dtype=torch.int32
    )
    tail = (lengths - lengths % pool)[:, None] + steps[:-1]
    return torch.cat(
        (
            expanded.flatten(1).clamp_min_(-1),
            torch.where(tail < lengths[:, None], tail, -1),
        ),
        dim=1,
    )


def _causal_indices(
    lengths: tuple[tuple[int, int], ...],
    rows: int,
    width: int,
    pool: int,
    zigzag: bool,
    device: torch.device,
) -> Tensor:
    """Build a short pack in one pass when every visible key fits the budget."""
    q, k = torch.tensor(lengths, dtype=torch.int32).to(device, non_blocking=True).T
    ends = q.cumsum(0, dtype=torch.int32)
    prefixes = k[1::2] if zigzag else k
    starts = prefixes.cumsum(0, dtype=torch.int32) - prefixes
    row = torch.arange(rows, dtype=torch.int32, device=device)
    run = torch.bucketize(row, ends, right=True)
    first = starts[run // 2 if zigzag else run]
    visible = (k - ends)[run] + row + 1
    col = torch.arange(width, dtype=torch.int32, device=device)
    indices = first[:, None] + col
    complete = visible - visible % pool
    indices.masked_fill_(col >= complete[:, None], -1)
    if pool > 1:
        # Match _expand_pools: the incomplete tail follows the space reserved
        # for all complete pools in this query run.
        steps = col[: pool - 1]
        tail = complete[:, None] + steps
        where = (k - k % pool)[run, None] + steps
        ids = torch.where(tail < visible[:, None], first[:, None] + tail, -1)
        indices.scatter_(1, where.long(), ids)
    return indices


class _Indexer(nn.Module):
    def __init__(self, config: MLAConfig) -> None:
        super().__init__()
        self.heads = config.index_n_heads
        self.width = config.index_head_dim
        self.topk = config.index_topk
        self.pool = getattr(config, "index_kpool", 1)
        self.wq_b = Linear(config.q_lora_rank, self.heads * self.width, bias=False)
        self.wk = Linear(config.hidden_size, self.width, bias=False)
        self.k_norm = nn.LayerNorm(
            self.width, eps=getattr(config, "index_norm_eps", 1e-6)
        )
        self.weights_proj = Linear(config.hidden_size, self.heads, bias=False)
        if self.pool > 1:
            self.index_kpool_compress_ape = nn.Parameter(
                torch.zeros(self.pool, self.width)
            )
            self.index_kpool_compress_gate = nn.Parameter(
                torch.zeros(self.width, config.hidden_size)
            )

    @torch.no_grad()
    def keys(self, x: Tensor, rotary: Tensor | None) -> Tensor:
        keys = _index_rope(self.k_norm(self.wk(x)), rotary)
        if self.pool > 1:
            return torch.cat((keys, F.linear(x, self.index_kpool_compress_gate)), -1)
        return keys

    def _pool(self, k: Tensor) -> Tensor:
        pool = self.pool
        keys, gate = k[: len(k) // pool * pool].unflatten(0, (-1, pool)).chunk(2, -1)
        logits = gate.float() + self.index_kpool_compress_ape.float()
        return (logits.softmax(1).to(keys.dtype) * keys).sum(1)

    @torch.no_grad()
    def forward(
        self,
        x: Tensor,
        qr: Tensor,
        keys: Tensor,
        rotary: Tensor | None,
        lengths: tuple[tuple[int, int], ...],
        *,
        zigzag: bool = False,
    ) -> Tensor:
        # Incomplete tails start *after* all selected pools, even on the
        # first rows where all the pool positions are still masked out.
        pools = min(self.topk, max(n for _, n in lengths)) // self.pool
        width = pools * self.pool + self.pool - 1
        if keys.size(-1) == 0:
            return _causal_indices(
                lengths, x.size(0) * x.size(1), width, self.pool, zigzag, x.device
            )
        q = _index_rope(self.wq_b(qr).reshape(-1, self.heads, self.width), rotary)
        weights = (
            self.weights_proj(x.flatten(0, 1)).float()
            * (self.heads * self.width) ** -0.5
        )
        keys = keys.flatten(0, 1)
        indices = torch.full((len(q), width), -1, device=x.device, dtype=torch.int32)
        q0 = k0 = 0
        for i, (queries, visible) in enumerate(lengths):
            rows = slice(q0, q0 + queries)
            start = visible - queries
            k = keys[k0 : k0 + visible]
            selected, _ = select_indices(
                q[rows],
                self._pool(k) if self.pool > 1 else k,
                weights[rows],
                ratio=self.pool,
                start=start,
                topk=self.topk // self.pool,
            )
            if self.pool > 1:
                selected = _expand_pools(selected, self.pool, start)
            indices[rows, : selected.size(1)] = torch.where(
                selected >= 0, selected + k0, -1
            )
            q0 += queries
            # Both zigzag runs use the same document prefix.
            if not zigzag or i % 2:
                k0 += visible
        return indices


class MLA(nn.Module):
    """Gather compact KV latents for either full or indexed causal attention.

    Full attention expands K/V on the query rank. Sparse attention absorbs
    the expansion into Q and the output and can reuse the index selection.
    """

    save_values = False

    def __init__(
        self,
        config: MLAConfig,
        layer_idx: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        c = config
        self.heads = c.num_attention_heads
        self.nope = c.qk_nope_head_dim
        self.extra = c.qk_rope_head_dim
        self.value = c.v_head_dim
        self.scale = (self.nope + self.extra) ** -0.5
        self.rope = None
        self.rotary_scale = 1.0
        if self.extra and not getattr(c, "mla_use_nope", False):
            rope = getattr(c, "rope_parameters")
            self.rope = rope
            if rope.get("rope_type") == "yarn":
                # Apply the all-dimension gain once per Q and K via the score
                # scale. Only the residual gain belongs in the rotary table.
                gain = 0.1 * math.log(max(1.0, rope["factor"]))
                all_dims = 1 + gain * rope.get("mscale_all_dim", 0)
                self.scale *= all_dims**2
                self.rotary_scale = (1 + gain * rope.get("mscale", 1)) / all_dims
        eps = getattr(c, "mla_norm_eps", 1e-6)
        self.q_a_proj = Linear(c.hidden_size, c.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(c.q_lora_rank, eps=eps)
        self.q_b_proj = Linear(
            c.q_lora_rank, self.heads * (self.nope + self.extra), bias=False
        )
        self.kv_a_proj_with_mqa = Linear(
            c.hidden_size, c.kv_lora_rank + self.extra, bias=False
        )
        self.kv_a_layernorm = nn.RMSNorm(c.kv_lora_rank, eps=eps)
        self.kv_b_proj = Linear(
            c.kv_lora_rank, self.heads * (self.nope + self.value), bias=False
        )
        self.o_proj = Linear(self.heads * self.value, c.hidden_size, bias=False)
        self.g_proj = (
            Linear(c.hidden_size, self.heads * self.value, bias=False)
            if getattr(c, "mla_use_output_gate", False)
            else None
        )
        self.sparse = c.index_topk > 0
        self.indexer = (
            _Indexer(c) if self.sparse and not _shared(c, layer_idx) else None
        )
        if device is not None or dtype is not None:
            self.to(device=device, dtype=dtype)

    def _rotary(self, positions: Tensor) -> Tensor:
        rope = self.rope
        assert rope is not None
        freq = _frequencies(
            positions.device,
            self.extra,
            rope["rope_theta"],
            rope.get("factor", 1.0),
            rope.get("original_max_position_embeddings", 0),
            rope.get("beta_fast", 32),
            rope.get("beta_slow", 1),
        )
        phase = positions.reshape(-1, 1).float() * freq
        table = torch.stack((phase.cos(), phase.sin()), -1).flatten(1)
        return table if self.rotary_scale == 1 else table * self.rotary_scale

    def _expand_kv(self, k: Tensor, extra: Tensor) -> tuple[Tensor, Tensor]:
        kv = self.kv_b_proj(k.squeeze(2)).unflatten(-1, (self.heads, -1))
        return pack_mla_kv(
            kv,
            extra,
            self.nope,
            save_values=self.save_values and torch.is_grad_enabled(),
        )

    def forward(
        self,
        x: Tensor,
        packed: PackedDocuments | None = None,
        cp: ContextShard | None = None,
        indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        batch, local, _ = x.shape
        packed = context_documents(x, packed, cp)
        rotary = None
        if self.rope is not None:
            if cp is not None:
                pos = cp.position_ids
            elif packed is not None:
                pos = packed.position_ids
            else:
                pos = torch.arange(local, device=x.device).expand(batch, -1)
            rotary = self._rotary(pos)

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr).reshape(-1, self.heads, self.nope + self.extra)
        latent = self.kv_a_proj_with_mqa(x)
        k, k_extra = latent.split((latent.size(-1) - self.extra, self.extra), -1)
        k = self.kv_a_layernorm(k)
        if not self.sparse:
            if rotary is not None:
                q = latent_rope(q, rotary)
                k_extra = latent_rope(k_extra, rotary)
            out = context_parallel_attention(
                q.view(batch, local, self.heads, -1),
                k.unsqueeze(2),
                k_extra.unsqueeze(2),
                group=cp.group if cp is not None else None,
                packed=packed,
                scaling=self.scale,
                expand_kv=self._expand_kv,
                batch_invariant=current_adapter_routing() is not None,
            )
            return self._output(x, out.flatten(2)), None
        wk, wv = self.kv_b_proj.weight.unflatten(0, (self.heads, -1)).split(
            (self.nope, self.value), 1
        )
        q = project_heads(q, wk, rotary)
        kv = torch.cat((k, k_extra), -1)
        if rotary is not None:
            kv = latent_rope(kv, rotary)

        docs = packed.physical_lengths if packed is not None else None
        keys = kv[..., :0].detach()
        if indices is None:
            if self.indexer is None:
                raise ValueError("A shared-index layer requires the previous selection")
            # Every rank must make the same decision about the wire width.
            longest = max(docs) if docs else cp.global_length if cp else local
            if longest > self.indexer.topk:
                keys = self.indexer.keys(x, rotary)

        zigzag = False
        if cp is not None and cp.group.size() > 1:
            lengths = cp.widths
            if torch.is_grad_enabled() and not kv.requires_grad:
                # Padding-only ranks must join the reduce-scatter in backward.
                kv = kv.detach().requires_grad_()
            # Keep just the documents seen by this rank and their causal
            # prefixes. Deterministic dKV workspace scales with this span.
            regions = query_regions(
                lengths, cp.group.rank(), cp.sequence_layout, docs, None
            )
            pairs = tuple(pair for _, runs in regions for pair in runs)
            spans = tuple(span for span, _ in regions)
            zigzag = cp.sequence_layout == ContextLayout.ZIGZAG
            if zigzag:
                # The late prefix contains the entire early one. Packed
                # GatherKV needs a span per run, so leave early spans empty.
                spans = (
                    tuple((lo, hi if i % 2 else lo) for i, (lo, hi) in enumerate(spans))
                    if docs
                    else spans[1:]
                )
            kv, keys = GatherKV.apply(
                kv.unsqueeze(2),
                keys.unsqueeze(2),
                lengths,
                cp.sequence_layout,
                spans,
                cp.group,
                True,
                docs if zigzag else None,
            )
            kv, keys = kv.squeeze(2), keys.squeeze(2)
        else:
            pairs = tuple((n, n) for n in (docs or (local,)))
        if indices is None:
            assert self.indexer is not None
            indices = self.indexer(x, qr, keys, rotary, pairs * batch, zigzag=zigzag)
        sinks = torch.full(
            (self.heads,), -torch.inf, dtype=torch.float32, device=x.device
        )
        query_lengths = kv_lengths = ()
        if current_adapter_routing() is not None:
            lengths = docs if docs is not None else (local,) * batch
            size = cp.group.size() if cp is not None and docs else 1
            query_lengths = tuple(n // size for n in lengths)
            kv_lengths = tuple(n for _, n in (pairs[1::2] if zigzag else pairs)) * batch
        out = sparse_mla(
            q,
            kv.flatten(0, 1).contiguous(),
            indices,
            sinks,
            self.scale,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        projected = project_heads(out, wv.mT).view(batch, local, -1)
        return self._output(x, projected), indices

    def _output(self, x: Tensor, projected: Tensor) -> Tensor:
        if self.g_proj is not None:
            projected = projected * self.g_proj(x).sigmoid()
        return self.o_proj(projected)


def mla_flops(
    batch: FlopBatch,
    config: MLAConfig,
    layer_idx: int,
    input_grad: bool,
    rank: int,
) -> FlopCount:
    """Count logical unabsorbed attention and discrete, forward-only indexing."""
    c = config
    h, heads = c.hidden_size, c.num_attention_heads
    qk, value = c.qk_nope_head_dim + c.qk_rope_head_dim, c.v_head_dim
    grad = input_grad or bool(rank) or batch.train_base
    total = linear_flops(batch, h, c.q_lora_rank, input_grad=input_grad, rank=rank)
    total += linear_flops(batch, c.q_lora_rank, heads * qk, input_grad=grad, rank=rank)
    total += linear_flops(
        batch, h, c.kv_lora_rank + c.qk_rope_head_dim, input_grad=input_grad, rank=rank
    )
    total += linear_flops(
        batch, c.kv_lora_rank, heads * (c.qk_nope_head_dim + value), input_grad=grad
    )
    total += linear_flops(batch, heads * value, h, input_grad=grad, rank=rank)
    if getattr(c, "mla_use_output_gate", False):
        total += linear_flops(batch, h, heads * value, input_grad=input_grad, rank=rank)

    pool = getattr(c, "index_kpool", 1)
    visible = scored = 0
    for n in batch.lengths:
        if not c.index_topk:
            visible += n * (n + 1) // 2
            continue
        # Sum floor(t / pool) and subsequently clip complete pools to
        # the budget. All tokens in a partial tail stay visible.
        groups = n // pool
        scored += groups * (n + 1) - pool * groups * (groups + 1) // 2
        excess = max(0, groups - c.index_topk // pool)
        dropped = pool * excess * (excess - 1) // 2 + excess * (n % pool + 1)
        visible += n * (n + 1) // 2 - pool * dropped
    work = 2 * visible * heads * (qk + value)
    total += FlopCount(
        forward=work,
        backward_activation=2 * work if grad and not batch.forward_only else 0,
    )
    if c.index_topk and not _shared(c, layer_idx):
        projection = c.q_lora_rank * c.index_head_dim * c.index_n_heads + h * (
            c.index_head_dim + c.index_n_heads
        )
        if pool > 1:
            projection += h * c.index_head_dim
        total += FlopCount(
            forward=2
            * (batch.tokens * projection + scored * c.index_n_heads * c.index_head_dim)
        )
    return total
