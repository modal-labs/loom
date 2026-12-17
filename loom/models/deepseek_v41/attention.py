"""Local windows and document-local sparse latent attention with cross-layer reuse."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn

from loom.kernels.attention.cp_exchange import WindowKV
from loom.kernels.attention.cp_gather import GatherKV
from loom.kernels.attention.sparse_mla.latent_rope import latent_rope
from loom.kernels.attention.sparse_mla.mla_indexer import select_indices
from loom.kernels.attention.sparse_mla.sparse_mla import sparse_mla
from loom.kernels.moe.router import router_projection
from loom.layers.context import SegmentedShard
from loom.numerics import DType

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
    rotary: Tensor
    indexed_rotary: Tensor
    global_positions: Tensor
    image_mask: Tensor | None = None
    window_lengths: tuple[int, ...] = ()

    @classmethod
    def prepare(
        cls,
        ids: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        c: DeepseekV41Config,
        *,
        has_images: bool = False,
        per_document: bool = False,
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
                query_ranges = tuple(
                    (p.start, p.start + p.position_ids.size(1)) for p in cp.parts
                )
            else:
                ranges = []
                for size in documents:
                    # Each packed document has its own causal coordinate system.
                    ranges.append((max(0, start), min(size, start + length)))
                    start -= size
                query_ranges = tuple(ranges)
        else:
            pos = torch.arange(full, device=ids.device).expand(batch, -1)
            documents = (full,) * batch
            query_ranges = ((start, start + length),) * batch
        local = pos if cp is None else cp.position_ids
        halo = c.sliding_window - 1 if cp is not None else 0
        window_lengths = ()
        if isinstance(cp, SegmentedShard) or (
            per_document and (len(documents) == 1 or cp is None or packed is None)
        ):
            # Give each document its own KV address space, including its halo.
            window_lengths = tuple(end - start + halo for start, end in query_ranges)
            last = torch.cat(
                [
                    torch.arange(halo, n, device=ids.device, dtype=torch.int32)
                    for n in window_lengths
                ]
            ).view(batch, length)
        else:
            columns = torch.arange(length, device=ids.device, dtype=torch.int32)
            rows = torch.arange(batch, device=ids.device, dtype=torch.int32)
            last = rows[:, None] * (length + halo) + columns + halo
        offset = torch.arange(
            1 - c.sliding_window, 1, device=ids.device, dtype=torch.int32
        )
        window = torch.where(
            local[..., None] + offset >= 0, last[..., None] + offset, -1
        ).flatten(0, 1)
        return cls(
            ids,
            local,
            cp,
            documents,
            query_ranges,
            window,
            _table(local, c, compressed=False),
            _table(local, c, compressed=True),
            pos,
            ids == c.image_token_id if has_images else None,
            window_lengths,
        )

    def windows(self, values: Tensor) -> tuple[Tensor, ...]:
        """Prepend each CP shard's own causal history to its local window."""

        def exchange(rows: Tensor, shard: ContextShard) -> Tensor:
            halves = WindowKV.apply(
                *rows.chunk(2, dim=-1), self.window.size(1) - 1, shard
            )
            return torch.cat(halves, dim=-1).flatten(0, 1)

        if isinstance(self.cp, SegmentedShard):
            widths = [end - start for start, end in self.query_ranges]
            parts = zip(values.split(widths, dim=1), self.cp.parts, strict=True)
            return tuple(exchange(rows, part) for rows, part in parts)
        kv = exchange(values, self.cp) if self.cp is not None else values.flatten(0, 1)
        return kv.split(self.window_lengths) if self.window_lengths else (kv,)


class Memory(NamedTuple):
    """The decoder passes immutable source outputs to later layers and their replays."""

    kv: Tensor
    keys: Tensor
    indices: Tensor
    candidates: tuple[Tensor | None, ...]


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
            value = router_projection(
                x, self.wkv.weight, batch_invariant=bool(seq.window_lengths)
            )
            gate = router_projection(
                x, self.wgate.weight, batch_invariant=bool(seq.window_lengths)
            )
        else:
            value, gate = self.wkv(x).chunk(2, dim=-1)
        if cp is not None:
            value, gate = GatherKV.apply(
                value.unsqueeze(-2),
                gate.unsqueeze(-2),
                cp.contiguous_lengths,
                cp.sequence_layout,
                ((0, cp.global_length),),
                cp.group,
            )
            value, gate = value.squeeze(-2), gate.squeeze(-2)
            if isinstance(cp, SegmentedShard):
                # All-gather returns rank-major rows. Pool in document order.
                widths = [end - start for start, end in seq.query_ranges]
                world = cp.group.size()

                def ordered(t: Tensor) -> Tensor:
                    docs = t.unflatten(1, (world, -1)).split(widths, dim=2)
                    return torch.cat([doc.flatten(1, 2) for doc in docs], dim=1)

                value, gate = ordered(value), ordered(gate)
        if self.wgate is None:
            return self.norm(
                torch.cat((value, gate), dim=-1).flatten(0, 1)
            ), seq.global_positions.flatten()

        def pairs(t: Tensor) -> Tensor:
            parts = t.flatten(0, 1).split(seq.documents, dim=0)
            return torch.cat([part[: len(part) // 2 * 2] for part in parts]).unflatten(
                0, (-1, 2)
            )

        latent = (pairs(value) * pairs(gate).softmax(1)).sum(1)
        return self.norm(latent.to(x.dtype)), pairs(seq.global_positions.unsqueeze(-1))[
            :, 0, 0
        ]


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
        candidates: tuple[Tensor | None, ...],
        offset: int,
    ) -> tuple[Tensor, tuple[Tensor | None, ...]]:
        ratio = c.compress_ratios[layer]
        q = self.wq_b(qr).reshape(-1, c.index_n_heads, c.index_head_dim)
        q = latent_rope(q, seq.indexed_rotary, format=DType.MXFP4)
        weights = (
            self.weights_proj(x.flatten(0, 1))
            * (c.index_head_dim * c.index_n_heads) ** -0.5
        )
        ids = seq.window.new_full((q.size(0), c.index_topk), -1)
        updated = []
        q_pos = k_pos = 0
        for i, (start, end) in enumerate(seq.query_ranges):
            n = seq.documents[i]
            size = n // ratio
            previous = candidates[i] if candidates else None
            if start < end:
                part = slice(q_pos, q_pos + end - start)
                idx, new = select_indices(
                    q[part],
                    keys[k_pos : k_pos + size],
                    weights[part],
                    ratio=ratio,
                    start=start,
                    topk=c.index_topk,
                    candidate_blocks=previous,
                    produce_candidates=layer == c.candidate_source_layer_id,
                    block_size=c.candidate_block_size,
                    topk_blocks=c.candidate_topk_blocks,
                )
                base = seq.window_lengths[i] if seq.window_lengths else offset + k_pos
                ids[part, : idx.size(-1)] = torch.where(idx >= 0, idx + base, -1)
                if layer == c.candidate_source_layer_id:
                    previous = new
                q_pos += end - start
            updated.append(previous)
            k_pos += size
        return torch.cat((seq.window, ids), dim=1), tuple(updated)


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
            candidates = ()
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
        windows = seq.windows(window)
        indices = seq.window
        kv_lengths = seq.window_lengths
        keys = windows
        if indexed:
            memory = self._memory(x, qr, seq, memory, windows[0].size(0), routing)
            indices = memory.indices
            ratio = c.compress_ratios[self.layer]
            latents = (memory.kv,)
            if kv_lengths:
                sizes = [n // ratio for n in seq.documents]
                latents = memory.kv.split(sizes)
                kv_lengths = tuple(
                    n + size for n, size in zip(kv_lengths, sizes, strict=True)
                )
            # Each document's compressed latents follow its own window keys.
            keys = tuple(t for pair in zip(windows, latents, strict=True) for t in pair)
        query_lengths = ()
        if kv_lengths:
            query_lengths = tuple(end - start for start, end in seq.query_ranges)
        if len(windows) > 1:
            offset = 0
            shifted = []
            for ids, n in zip(indices.split(query_lengths), kv_lengths, strict=True):
                shifted.append(torch.where(ids >= 0, ids + offset, -1))
                offset += n
            indices = torch.cat(shifted)
        out = sparse_mla(
            q,
            keys[0] if len(keys) == 1 else torch.cat(keys),
            indices,
            self.attn_sink,
            c.head_dim**-0.5,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        out = latent_rope(out, rotary, inverse=True, format=DType.MXFP8)
        # The first output projection is block-diagonal, one block per head group.
        groups = out.view(-1, c.o_groups, self.wo_a.in_features)
        weight = self.wo_a.weight.view(c.o_groups, c.o_lora_rank, -1)
        projected = torch.einsum("tgd,grd->tgr", groups, weight)
        return self.wo_b(projected.reshape(*x.shape[:2], -1)), memory
