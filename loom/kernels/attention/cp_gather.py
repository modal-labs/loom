"""Sequence-parallel queries with one KV all-gather and its reduce-scatter adjoint."""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate, pairwise

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import wait_tensor

from ...parallelism import ContextLayout
from ..autograd import Function, FunctionCtx
from .cp_exchange import ensure_grad_participation
from .cp_layout import document_zigzag_spans


def _ownership(
    lengths: tuple[int, ...],
    layout: ContextLayout,
    documents: tuple[int, ...] | None = None,
) -> list[tuple[int, int, int]]:
    """(owner, local offset, length) in global sequence order."""
    if layout == ContextLayout.CONTIGUOUS:
        return [(rank, 0, n) for rank, n in enumerate(lengths)]
    if len(set(lengths)) != 1 or lengths[0] % 2:
        raise ValueError("zigzag requires equal, even sequence lengths on all CP ranks")
    world = len(lengths)
    ordered = []
    offset = 0
    for n in documents or (sum(lengths),):
        half, remainder = divmod(n, 2 * world)
        if not half or remainder:
            raise ValueError(
                "each physical document length must be divisible by 2 × CP"
            )
        ordered.extend((r, offset, half) for r in range(world))
        ordered.extend((r, offset + half, half) for r in reversed(range(world)))
        offset += 2 * half
    return ordered


def query_regions(
    lengths: tuple[int, ...],
    rank: int,
    layout: ContextLayout,
    documents: tuple[int, ...] | None,
    window: int | None,
    *,
    kv_alignment: int = 1,
) -> list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]]:
    """For each local query run, find the visible KV span and per-document Q/K lengths."""

    def visible_start(first: int, query: int) -> int:
        if window is None:
            return first
        skip = max(0, query + 1 - window - first)
        return first + skip - skip % kv_alignment

    documents = documents or (sum(lengths),)
    if layout == ContextLayout.ZIGZAG and len(lengths) == 1:
        layout = ContextLayout.CONTIGUOUS
    if layout == ContextLayout.ZIGZAG:
        if len(set(lengths)) != 1 or sum(documents) != sum(lengths):
            raise ValueError(
                "document zigzag requires equal CP shards covering the pack"
            )
        spans = document_zigzag_spans(documents, len(lengths), rank)
        regions = []
        start = 0
        for i, n in enumerate(documents):
            for lo, hi in spans[2 * i : 2 * i + 2]:
                visible = visible_start(start, lo)
                regions.append(((visible, hi), ((hi - lo, hi - visible),)))
            start += n
        return regions
    docs = tuple(pairwise(accumulate(documents, initial=0)))
    regions = []
    position = 0
    for owner, _, n in _ownership(lengths, layout):
        end = position + n
        if rank == owner:
            pairs = []
            for first, last in docs:
                start, stop = max(position, first), min(end, last)
                if start >= stop:
                    continue
                # FA4 bottom-right aligns causal Q with its KV suffix. Trim
                # unobservable keys; document boundaries stay independent.
                visible = visible_start(first, start)
                if not pairs:
                    key_start = visible
                pairs.append((stop - start, stop - visible))
            regions.append(((key_start, end), tuple(pairs)))
        position = end
    return regions


def _use_cuda_layout(t: Tensor, fused: bool) -> bool:
    return (
        fused
        and t.is_cuda
        and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def pack_kv(k: Tensor, v: Tensor, lengths: tuple[int, ...], fused: bool) -> Tensor:
    """Return [max_tokens, batch, kv_heads, key_dim + value_dim] for all-gather."""
    local, max_len = k.size(1), max(lengths)
    if _use_cuda_layout(k, fused):
        from .cp_gather_layout import pack

        return pack((k, v), ((0, local),), (local,), max_len, False)
    wire = torch.cat((k.transpose(0, 1), v.transpose(0, 1)), dim=-1)
    if local < max_len:
        wire = torch.cat((wire, wire.new_zeros((max_len - local, *wire.shape[1:]))))
    return wire


def arrange_kv(
    received: Tensor,
    lengths: tuple[int, ...],
    layout: ContextLayout,
    fused: bool,
    documents: tuple[int, ...] | None = None,
) -> Tensor:
    """Place received KV rows in chronological order and trim uneven-rank padding."""
    max_len = max(lengths)
    if layout == ContextLayout.CONTIGUOUS and min(lengths) == max_len:
        return received
    if documents is None and _use_cuda_layout(received, fused):
        from .cp_gather_layout import arrange

        return arrange(received, lengths, layout == ContextLayout.ZIGZAG)
    rank_rows = received.unflatten(0, (len(lengths), max_len))
    return torch.cat(
        [rank_rows[r, s : s + n] for r, s, n in _ownership(lengths, layout, documents)]
    )


def pack_kv_grads(
    grads: tuple[Tensor, ...],
    spans: tuple[tuple[int, int], ...],
    lengths: tuple[int, ...],
    layout: ContextLayout,
    fused: bool,
    documents: tuple[int, ...] | None = None,
) -> Tensor:
    """Sum local query contributions in token-owner order for reduce-scatter."""
    world, max_len = len(lengths), max(lengths)
    if documents is None and len(spans) <= 2 and _use_cuda_layout(grads[0], fused):
        from .cp_gather_layout import pack

        return pack(grads, spans, lengths, max_len, layout == ContextLayout.ZIGZAG)
    batch, _, heads, key_dim = grads[0].shape
    value_dim = grads[1].size(-1)
    wire = grads[0].new_zeros((world, max_len, batch, heads, key_dim + value_dim))
    position = 0
    contributions = tuple(zip(spans, grads[::2], grads[1::2], strict=True))
    for i, (rank, offset, n) in enumerate(_ownership(lengths, layout, documents)):
        # A document's KV rows only receive contributions from that document's
        # pair of local query chunks. Keep the reference path linear in pack size.
        first = 2 * (i // (2 * world))
        visible = (
            contributions[first : first + 2]
            if documents and layout == ContextLayout.ZIGZAG
            else contributions
        )
        for (start, end), dk, dv in visible:
            lo, hi = max(start, position), min(end, position + n)
            if hi <= lo:
                continue
            dest = wire[rank, offset + lo - position : offset + hi - position]
            source = slice(lo - start, hi - start)
            dest[..., :key_dim].add_(dk[:, source].transpose(0, 1))
            dest[..., key_dim:].add_(dv[:, source].transpose(0, 1))
        position += n
    return wire.flatten(0, 1)


# Training saves the adjoint even if scoring populated the cache.
@lru_cache(maxsize=4)
@torch.inference_mode(False)
def _document_indices(
    documents: tuple[int, ...],
    spans: tuple[tuple[int, int], ...],
    world: int,
    stream: torch.cuda.Stream,
) -> tuple[Tensor, Tensor]:
    # Share the maps across layers using the same pack and stream. Four cached
    # 256K-token CP2 packs use 13 MiB total with full causal attention.
    from .cp_gather_layout import document_indices

    rows = []
    start = packed = 0
    for i, n in enumerate(documents):
        for lo, hi in spans[2 * i : 2 * i + 2]:
            rows.append((start, n // (2 * world), lo - start, hi - start, packed))
            packed += hi - lo
        start += n
    metadata = torch.tensor(rows, dtype=torch.int64, device=stream.device)
    return document_indices(metadata, start // world, world, packed, max(documents))


class _GatherKVCtx(FunctionCtx):
    lengths: tuple[int, ...]
    group: dist.ProcessGroup
    layout: ContextLayout
    spans: tuple[tuple[int, int], ...]
    local: int
    fused: bool
    documents: tuple[int, ...] | None


def gather_kv(
    k: Tensor,
    v: Tensor,
    lengths: tuple[int, ...],
    layout: ContextLayout,
    spans: tuple[tuple[int, int], ...],
    group: dist.ProcessGroup,
    *,
    fused: bool = False,
    documents: tuple[int, ...] | None = None,
) -> tuple[Tensor, ...]:
    """Gather K/V together and return views of just the needed key regions."""
    if not v.requires_grad:
        k = ensure_grad_participation(k)
    return _GatherKV.apply(k, v, lengths, layout, spans, group, fused, documents)


class _GatherKV(Function):
    @staticmethod
    def forward(
        ctx: _GatherKVCtx,
        k: Tensor,
        v: Tensor,
        lengths: tuple[int, ...],
        layout: ContextLayout,
        spans: tuple[tuple[int, int], ...],
        group: dist.ProcessGroup,
        fused: bool,
        documents: tuple[int, ...] | None,
    ) -> tuple[Tensor, ...]:
        wire = pack_kv(k, v, lengths, fused)
        op = torch.ops._c10d_functional
        received = wait_tensor(
            op.all_gather_into_tensor(wire, len(lengths), group.group_name)
        )
        ctx.lengths, ctx.layout, ctx.spans, ctx.group = lengths, layout, spans, group
        ctx.local, ctx.fused = k.size(1), fused
        ctx.documents = documents
        if documents is not None:
            if _use_cuda_layout(k, fused):
                from .cp_gather_layout import gather_document_prefixes

                index, adjoint = _document_indices(
                    documents, spans, len(lengths), torch.cuda.current_stream(k.device)
                )
                ctx.save_for_backward(adjoint)
                packed = gather_document_prefixes(received, index)
            else:
                ordered = arrange_kv(received, lengths, layout, False, documents)
                packed = torch.cat([ordered[lo:hi] for lo, hi in spans])
            return packed.transpose(0, 1).split((k.size(-1), v.size(-1)), dim=-1)
        output = arrange_kv(received, lengths, layout, fused).transpose(0, 1)
        return tuple(
            part
            for start, end in spans
            for part in output[:, start:end].split((k.size(-1), v.size(-1)), dim=-1)
        )

    @staticmethod
    def backward(ctx: _GatherKVCtx, *grads: Tensor) -> tuple[Tensor | None, ...]:
        if ctx.documents is not None and _use_cuda_layout(grads[0], ctx.fused):
            from .cp_gather_layout import pack_document_grads

            (adjoint,) = ctx.saved_tensors
            wire = pack_document_grads(grads[0], grads[1], adjoint)
        else:
            if ctx.documents is not None:
                counts = tuple(hi - lo for lo, hi in ctx.spans)
                dk, dv = (g.split(counts, dim=1) for g in grads)
                grads = tuple(t for pair in zip(dk, dv, strict=True) for t in pair)
            wire = pack_kv_grads(
                grads, ctx.spans, ctx.lengths, ctx.layout, ctx.fused, ctx.documents
            )
        op = torch.ops._c10d_functional
        reduced = wait_tensor(
            op.reduce_scatter_tensor(
                wire, "sum", len(ctx.lengths), ctx.group.group_name
            )
        )
        dk, dv = (
            reduced[: ctx.local]
            .transpose(0, 1)
            .split((grads[0].size(-1), grads[1].size(-1)), -1)
        )
        return dk, dv, None, None, None, None, None, None
