"""Stable adapter ordering of whole documents in an optimizer batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby

import torch
import torch.distributed as dist
from torch import Tensor

from .engine import Microbatch, PackedDocuments
from .kernels.attention.cp_layout import aligned_document_lengths
from .token_file import _equalize_calls


def plan_adapter_packs(
    lengths: Sequence[int],
    slots: Sequence[int],
    *,
    max_tokens: int,
    min_packs: int = 1,
    alignment: int = 1,
) -> list[tuple[int, ...]]:
    """Group source document indices into token-capped packs in stable adapter order.

    Lengths are indivisible document widths. Each document rounds up to
    alignment before packing under max_tokens. A narrow cap can require extra packs.
    """
    if len(lengths) == 0 or len(lengths) != len(slots) or min(lengths) < 1:
        raise ValueError("expected one positive length and one slot per document")
    if alignment < 1 or not 1 <= min_packs <= len(lengths) or min(slots) < 0:
        raise ValueError("invalid adapter slots, alignment or minimum pack count")
    cap = max_tokens - (max_tokens % alignment)
    order = sorted(range(len(lengths)), key=slots.__getitem__)
    return _pack_order(
        order, aligned_document_lengths(lengths, alignment), cap, min_packs
    )


def _pack_order(
    order: Sequence[int], lengths: Sequence[int], cap: int, min_packs: int
) -> list[tuple[int, ...]]:
    if max(lengths) > cap:
        raise ValueError("a whole document exceeds the aligned microbatch token cap")
    spans = []
    start = size = 0
    for i, doc in enumerate(order):
        if size + lengths[doc] > cap:
            spans.append((start, i))
            start, size = i, 0
        size += lengths[doc]
    spans.append((start, len(order)))
    spans = _equalize_calls(spans, max(min_packs, len(spans)))
    return [tuple(order[a:b]) for a, b in spans]


@dataclass(frozen=True)
class _Document:
    source: Microbatch
    start: int
    stop: int
    first_slot: int
    last_slot: int
    real_length: int

    @property
    def width(self) -> int:
        return self.stop - self.start

    def rows(self, value: Tensor) -> Tensor:
        return value.reshape(-1)[self.start : self.stop]


def _materialize(docs: list[_Document], packed: bool) -> Microbatch:
    ids = [d.rows(d.source.input_ids) for d in docs]
    masks = [d.source.loss_mask for d in docs]
    slots = [d.source.adapter_slots for d in docs]
    join = torch.cat if packed else torch.stack
    shape = (1, -1) if packed else (len(docs), -1)
    input_ids = join(ids).view(shape)
    mask = (
        join(
            [
                d.rows(m) if m is not None else torch.ones_like(t, dtype=torch.bool)
                for d, m, t in zip(docs, masks, ids, strict=True)
            ]
        ).view(shape)
        if any(m is not None for m in masks)
        else None
    )
    adapter_slots = None
    if any(s is not None for s in slots):
        if all(d.first_slot == d.last_slot for d in docs):
            adapter_slots = input_ids.new_tensor([d.first_slot for d in docs])
        else:
            adapter_slots = join(
                [
                    d.rows(s) if s is not None else torch.zeros_like(t)
                    for d, s, t in zip(docs, slots, ids, strict=True)
                ]
            ).view(shape)
    layout = None
    if packed:
        widths = tuple(d.width for d in docs)
        pos = [
            d.rows(d.source.packed.position_ids)
            if d.source.packed is not None
            else torch.arange(d.width, device=input_ids.device)
            for d in docs
        ]
        layout = PackedDocuments(
            widths,
            torch.cat(pos).unsqueeze(0),
            input_ids.new_tensor(
                list(accumulate(widths, initial=0)), dtype=torch.int32
            ),
            tuple(d.real_length for d in docs),
        )
    return Microbatch(input_ids, mask, layout, adapter_slots)


def _split_packs(packs: list[tuple[int, ...]], target: int) -> list[tuple[int, ...]]:
    indices = [i for pack in packs for i in pack]
    ends = list(accumulate(map(len, packs), initial=0))
    return [
        tuple(indices[start:stop])
        for start, stop in _equalize_calls(
            list(zip(ends[:-1], ends[1:], strict=True)), target
        )
    ]


def order_adapter_microbatches(
    batches: Sequence[Microbatch],
    *,
    group: dist.ProcessGroup | None = None,
    cp_alignment: int = 1,
) -> tuple[list[Microbatch], list[tuple[int, ...]]]:
    """Stable-sort one replica's whole optimizer batch before slicing its CP shards.

    Return the original flat document indices for every new microbatch. Keep
    rectangular input for models that received ordinary independent rows.
    DDP replicas may own different documents; they agree on a backward-call
    count before starting the model, and never exchange data to perform the sort.
    """
    if not batches or cp_alignment < 1:
        raise ValueError("an optimizer batch requires documents and positive alignment")
    documents = []
    original = []
    for batch in batches:
        widths = (
            batch.packed.physical_lengths
            if batch.packed
            else (batch.input_ids.size(1),) * batch.input_ids.size(0)
        )
        bounds = batch._slot_bounds or ((0, 0),) * len(widths)
        start = 0
        original.append(tuple(range(len(documents), len(documents) + len(widths))))
        real = batch.packed.real_lengths if batch.packed is not None else widths
        for width, n, (lo, hi) in zip(widths, real, bounds, strict=True):
            documents.append(_Document(batch, start, start + width, lo, hi, n))
            start += width

    packed = any(b.packed is not None for b in batches)
    ordered = all(a.last_slot <= b.first_slot for a, b in zip(documents, documents[1:]))
    packs = original
    decreasing = any(b._decreasing_slots for b in batches)
    overlap = False
    if not ordered:
        order = sorted(
            range(len(documents)),
            key=lambda i: (documents[i].first_slot, documents[i].last_slot),
        )
        overlap = any(
            documents[a].last_slot > documents[b].first_slot
            for a, b in zip(order, order[1:])
        )
        physical = aligned_document_lengths([d.width for d in documents], cp_alignment)
        cap = max(sum(physical[i] for i in pack) for pack in original)
        if packed:
            # order already accounts for valid ascending intra-document changes.
            packs = _pack_order(order, physical, cap, len(batches))
        else:
            packs = []
            for width, indices in groupby(order, key=lambda i: documents[i].width):
                indices = list(indices)
                aligned_width = (
                    (width + cp_alignment - 1) // cp_alignment * cp_alignment
                )
                rows = cap // aligned_width
                packs.extend(
                    tuple(indices[i : i + rows]) for i in range(0, len(indices), rows)
                )
            if len(packs) < len(batches):
                packs = _split_packs(packs, len(batches))

    count = len(packs)
    if group is not None:
        # One replica's invalid document layout must stop all participants
        # before another can enter a model forward and wait in a collective.
        status = torch.tensor(
            (count, decreasing, overlap), device=batches[0].input_ids.device
        )
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
        count, decreasing, overlap = status.tolist()
    if decreasing or overlap:
        reason = "overlapping adapter ranges" if overlap else "decreasing adapter slots"
        raise ValueError(
            f"{reason} cannot be globally sorted while preserving causal token order within documents"
        )
    if count > len(packs):
        packs = _split_packs(packs, min(count, len(documents)))
    if packs == original:
        result = list(batches)
    else:
        result = [
            _materialize([documents[i] for i in indices], packed) for indices in packs
        ]
    # An existing DP shard can have fewer whole documents than another needs
    # backward calls. Participate with two masked tokens of an already active
    # slot; no target count, gradient contribution or new optimizer state.
    if count > len(result):
        last = documents[packs[-1][-1]]
        ids = last.rows(last.source.input_ids)[:2].reshape(1, 2)
        slots = (
            ids.new_tensor([last.last_slot])
            if last.source.adapter_slots is not None
            else None
        )
        empty = Microbatch(
            ids, torch.zeros_like(ids, dtype=torch.bool), adapter_slots=slots
        )
        result.extend([empty] * (count - len(result)))
        packs.extend([()] * (count - len(packs)))
    return result, packs
