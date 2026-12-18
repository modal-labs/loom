"""Local windows and document-local sparse latent attention with cross-layer reuse."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from loom.kernels.attention.cp_exchange import HaloExchange
from loom.kernels.attention.cp_gather import gather_kv
from loom.kernels.attention.sparse_mla.latent_rope import latent_rope
from loom.kernels.attention.sparse_mla.mla_indexer import select_indices
from loom.kernels.attention.sparse_mla.sparse_mla import sparse_mla
from loom.kernels.moe.grouped_linear import grouped_linear
from loom.kernels.moe.router import router_projection
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.context import SegmentedShard, history_positions
from loom.layers.linear import LoRALinear, project_lora_a
from loom.numerics import DType
from loom.tracing import adapter_range

from .checkpoint import DeepseekV41Config

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard

    from .model import LayerRouting


def _table(pos: Tensor, c: DeepseekV41Config, *, compressed: bool) -> Tensor:
    dim = c.qk_rope_head_dim
    base = c.compress_rope_theta if compressed else c.rope_theta
    lanes = torch.arange(dim // 2, device=pos.device, dtype=torch.float32)
    freq = 1.0 / (base ** (2 * lanes / dim))
    if compressed:
        # YaRN on indexed layers only. The uncompressed window uses plain RoPE.
        def boundary(turns: int) -> float:
            return dim * math.log(65536 / (turns * 2 * math.pi)) / (2 * math.log(base))

        low = max(0, math.floor(boundary(32)))
        high = min(dim - 1, math.ceil(boundary(1)))
        ramp = ((lanes - low) / max(high - low, 1e-3)).clamp(0, 1)
        freq = freq / 16 * ramp + freq * (1 - ramp)
    phase = pos.flatten().float()[:, None] * freq
    return torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(1)


@dataclass(frozen=True)
class Sequence:
    ids: Tensor
    positions: Tensor
    cp: ContextShard | None
    documents: tuple[int, ...]
    query_ranges: tuple[tuple[int, int], ...]
    window: Tensor
    history: HaloExchange
    rotary: Tensor
    indexed_rotary: Tensor
    global_positions: Tensor
    image_mask: Tensor | None = None

    @classmethod
    def prepare(
        cls,
        ids: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        c: DeepseekV41Config,
        *,
        has_images: bool = False,
    ) -> Sequence:
        batch, length = ids.shape
        if cp is not None:
            if cp.contiguous_lengths[cp.group.rank()] != length:
                raise ValueError("DeepSeek requires contiguous context shards")
            packed = cp.packed
            if cp.group.size() == 1:
                cp = None
        full = length if cp is None else cp.global_length
        start = 0 if cp is None else cp.start
        if packed is not None:
            if batch != 1 or sum(packed.physical_lengths) != full:
                raise ValueError("Packed documents must cover one complete row")
            pos = packed.position_ids
            documents = packed.physical_lengths
            if isinstance(cp, SegmentedShard):
                rank = cp.group.rank()
                query_ranges = tuple(
                    (rank * n, (rank + 1) * n) for n in cp.document_widths
                )
            else:
                ranges = []
                for size in documents:
                    # Each packed document has its own causal coordinate system.
                    ranges.append(
                        (min(size, max(0, start)), max(0, min(size, start + length)))
                    )
                    start -= size
                query_ranges = tuple(ranges)
        else:
            pos = torch.arange(full, device=ids.device).expand(batch, -1)
            documents = (full,) * batch
            query_ranges = ((start, start + length),) * batch
        local = pos if cp is None else cp.position_ids
        history_pos = history_positions(local, packed, cp)
        halo = c.sliding_window - 1 if cp is not None else 0
        history = HaloExchange(cp, halo)
        indices = history.indices(ids.device)
        if indices is not None:
            last = indices.int().view_as(ids)
        else:
            columns = torch.arange(length, device=ids.device, dtype=torch.int32)
            rows = torch.arange(batch, device=ids.device, dtype=torch.int32)
            last = rows[:, None] * (length + halo) + columns + halo
        offset = torch.arange(
            1 - c.sliding_window, 1, device=ids.device, dtype=torch.int32
        )
        window = torch.where(
            history_pos[..., None] + offset >= 0, last[..., None] + offset, -1
        ).flatten(0, 1)
        return cls(
            ids,
            history_pos,
            cp,
            documents,
            query_ranges,
            window,
            history,
            _table(local, c, compressed=False),
            _table(local, c, compressed=True),
            pos,
            ids == c.image_token_id if has_images else None,
        )

    @property
    def query_lengths(self) -> tuple[int, ...]:
        return tuple(end - start for start, end in self.query_ranges)

    def windows(self, values: Tensor) -> Tensor:
        """Prepend each CP shard's own causal history to its local window."""
        return self.history.prepend(values).flatten(0, 1)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _compression_order(
    documents: tuple[int, ...], world: int, ratio: int, device: torch.device
) -> Tensor | None:
    """Restore document order after rank-major gather and skip incomplete pairs."""
    if world == 1 and all(n % ratio == 0 for n in documents):
        return None
    lengths = np.asarray(documents)
    complete = lengths - lengths % ratio
    start = lengths.cumsum() - lengths
    doc = np.repeat(np.arange(len(lengths)), complete)
    pos = np.arange(sum(complete)) - (complete.cumsum() - complete)[doc]
    width = lengths[doc] // world
    order = pos // width * (sum(documents) // world) + start[doc] // world + pos % width
    return torch.from_numpy(order).to(device, non_blocking=True)


class Memory(NamedTuple):
    """The decoder passes immutable source outputs to later layers and their replays."""

    kv: Tensor
    keys: Tensor
    indices: Tensor
    candidates: Tensor | None


class Compressor(nn.Module):
    def __init__(self, c: DeepseekV41Config, ratio: int) -> None:
        super().__init__()
        self.ratio = ratio
        self.wkv = nn.Linear(c.hidden_size, c.head_dim, bias=False)
        self.wgate = (
            nn.Linear(c.hidden_size, c.head_dim, bias=False) if ratio == 2 else None
        )
        self.norm = nn.RMSNorm(c.head_dim, eps=c.rms_norm_eps)

    def forward(self, x: Tensor, seq: Sequence) -> tuple[Tensor, Tensor]:
        cp = seq.cp
        # Gather projections before pooling. A CP cut can bisect a pair,
        # and an odd document's final token must never pair with the next one.
        if self.wgate is not None:
            value = router_projection(x, self.wkv.weight)
            gate = router_projection(x, self.wgate.weight)
        else:
            value, gate = self.wkv(x).chunk(2, dim=-1)
        if cp is not None:
            value, gate = gather_kv(
                value.unsqueeze(-2),
                gate.unsqueeze(-2),
                cp.contiguous_lengths,
                cp.sequence_layout,
                ((0, cp.global_length),),
                cp.group,
            )
            value, gate = value.squeeze(-2), gate.squeeze(-2)
        value, gate = value.flatten(0, 1), gate.flatten(0, 1)
        pos = seq.global_positions.flatten()
        world = cp.group.size() if isinstance(cp, SegmentedShard) else 1
        order = _compression_order(seq.documents, world, self.ratio, x.device)
        if order is not None:
            value = value.index_select(0, order)
            gate = gate.index_select(0, order)
            if world == 1:
                pos = pos.index_select(0, order)
        if self.wgate is None:
            return self.norm(torch.cat((value, gate), dim=-1)), pos
        latent = (
            value.unflatten(0, (-1, 2)) * gate.unflatten(0, (-1, 2)).softmax(1)
        ).sum(1)
        return self.norm(latent.to(x.dtype)), pos[::2]


class Indexer(nn.Module):
    def __init__(self, c: DeepseekV41Config, source: bool) -> None:
        super().__init__()
        self.wq_b = nn.Linear(
            c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False
        )
        self.weights_proj = nn.Linear(c.hidden_size, c.index_n_heads, bias=False)
        if source:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = nn.RMSNorm(c.index_head_dim, eps=c.rms_norm_eps)

    @torch.no_grad()
    def select(
        self,
        c: DeepseekV41Config,
        layer: int,
        x: Tensor,
        qr: Tensor,
        keys: Tensor,
        seq: Sequence,
        candidates: Tensor | None,
        offset: int,
    ) -> tuple[Tensor, Tensor | None]:
        ratio = c.compress_ratios[layer]
        q = self.wq_b(qr).reshape(-1, c.index_n_heads, c.index_head_dim)
        q = latent_rope(q, seq.indexed_rotary, format=DType.MXFP4)
        weights = (
            self.weights_proj(x.flatten(0, 1))
            * (c.index_head_dim * c.index_n_heads) ** -0.5
        )
        sizes = tuple(n // ratio for n in seq.documents)
        ids, updated = select_indices(
            q,
            keys,
            weights,
            ratio=ratio,
            ranges=seq.query_ranges,
            key_lengths=sizes,
            topk=c.index_topk,
            candidate_blocks=candidates,
            produce_candidates=layer == c.candidate_source_layer_id,
            block_size=c.candidate_block_size,
            topk_blocks=c.candidate_topk_blocks,
        )
        # Compressed keys follow the packed window keys.
        offsets = np.cumsum((offset, *sizes[:-1]))
        shifts = torch.from_numpy(
            np.repeat(offsets, seq.query_lengths).astype(np.int32)
        ).to(x.device, non_blocking=True)
        ids = torch.where(ids >= 0, ids + shifts[:, None], -1)
        if updated is not None:
            candidates = updated
        return torch.cat((seq.window, ids), dim=1), candidates


def _grouped_update(layer: LoRALinear, x: Tensor, base: Tensor) -> Tensor:
    """Add a block-diagonal projection's adapter: A is shared and B has one block per group."""
    if layer._has_overrides():
        raise ValueError("Grouped adapters compute in the activation dtype")
    groups = x.size(1)
    routing = current_adapter_routing()
    if routing is None or not x.numel():
        if not layer.rank:
            return base
        a, b = layer.active_weights()
        with adapter_range(f"{layer.projection}.A"):
            low = project_lora_a(x, a.to(x.dtype))
        with adapter_range(f"{layer.projection}.B"):
            blocks = b.to(x.dtype).view(groups, -1, b.size(1))
            return base + torch.einsum("tgk,grk->tgr", low, blocks)
    a, b = layer.packed_weights(routing)
    with adapter_range(f"{layer.projection}.A"):
        low = grouped_linear(x.flatten(0, 1), a, routing.ends * groups)
    # Token rows keep one span per adapter, so B becomes block diagonal over groups.
    eye = torch.eye(groups, dtype=b.dtype, device=b.device)
    blocks = torch.einsum("kgor,gh->kgohr", b.unflatten(1, (groups, -1)), eye)
    with adapter_range(f"{layer.projection}.B"):
        out = grouped_linear(
            low.view(x.size(0), -1),
            blocks.reshape(*b.shape[:2], -1),
            routing.ends,
            residual=base.flatten(1),
        )
    return out.view_as(base)


class Attention(nn.Module):
    def __init__(self, c: DeepseekV41Config, layer: int) -> None:
        super().__init__()
        self.config, self.layer = c, layer
        h, d = c.hidden_size, c.head_dim
        self.wq_a = nn.Linear(h, c.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(c.q_lora_rank, eps=c.rms_norm_eps)
        self.wq_b = nn.Linear(c.q_lora_rank, c.num_attention_heads * d, bias=False)
        self.wkv = nn.Linear(h, d, bias=False)
        self.kv_norm = nn.RMSNorm(d, eps=c.rms_norm_eps)
        self.attn_sink = nn.Parameter(
            torch.empty(c.num_attention_heads, dtype=torch.float32)
        )
        self.wo_a = nn.Linear(
            c.num_attention_heads * d // c.o_groups,
            c.o_groups * c.o_lora_rank,
            bias=False,
        )
        self.wo_b = nn.Linear(c.o_groups * c.o_lora_rank, h, bias=False)
        source = layer in c.kv_source_layer_ids
        self.compressor = Compressor(c, c.compress_ratios[layer]) if source else None
        self.indexer = Indexer(c, source) if layer in c.index_source_layer_ids else None

    def _memory(
        self,
        x: Tensor,
        qr: Tensor,
        seq: Sequence,
        memory: Memory | None,
        offset: int,
        routing: LayerRouting | None,
    ) -> Memory:
        c = self.config
        if self.indexer is None:
            assert memory is not None
            return memory
        if self.compressor is not None:
            latent, pos = self.compressor(x, seq)
            rotary = _table(pos, c, compressed=True)
            with torch.no_grad():
                keys = self.indexer.k_norm(self.indexer.wk(latent))
                keys = latent_rope(keys, rotary, format=DType.MXFP4)
            kv = latent_rope(latent, rotary, format=DType.NVFP4)
            candidates = None
        else:
            assert memory is not None
            kv, keys, _, candidates = memory
        # Indexing is discrete. Only the compressed latent needs a gradient.
        if routing is not None and routing.attention is not None:
            indices, candidates = routing.attention
        else:
            indices, candidates = self.indexer.select(
                c, self.layer, x, qr, keys, seq, candidates, offset
            )
            if routing is not None:
                routing.attention = indices, candidates
        return Memory(kv, keys, indices, candidates)

    def forward(
        self,
        x: Tensor,
        seq: Sequence,
        memory: Memory | None,
        routing: LayerRouting | None = None,
    ) -> tuple[Tensor, Memory | None]:
        c = self.config
        indexed = c.compress_ratios[self.layer] > 0
        rotary = seq.indexed_rotary if indexed else seq.rotary
        qr = self.q_norm(self.wq_a(x))
        q = latent_rope(
            self.wq_b(qr).reshape(-1, c.num_attention_heads, c.head_dim), rotary
        )
        window = latent_rope(self.kv_norm(self.wkv(x)), rotary, format=DType.MXFP8)
        keys = seq.windows(window)
        indices = seq.window
        if indexed:
            memory = self._memory(x, qr, seq, memory, keys.size(0), routing)
            indices = memory.indices
            keys = torch.cat((keys, memory.kv))
        out = sparse_mla(
            q,
            keys,
            indices,
            self.attn_sink,
            c.head_dim**-0.5,
        )
        out = latent_rope(out, rotary, inverse=True, format=DType.MXFP8)
        # The first output projection is block-diagonal, one block per head group.
        groups = out.view(-1, c.o_groups, self.wo_a.in_features)
        weight = self.wo_a.weight.view(c.o_groups, c.o_lora_rank, -1)
        projected = torch.einsum("tgd,grd->tgr", groups, weight)
        if isinstance(self.wo_a, LoRALinear):
            projected = _grouped_update(self.wo_a, groups, projected)
        return self.wo_b(projected.reshape(*x.shape[:2], -1)), memory
