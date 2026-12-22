"""Stable adapter ordering of whole documents in an optimizer batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby

import torch
import torch.distributed as dist
from torch import Tensor

from . import IGNORE_INDEX
from .engine import Microbatch, PackedDocuments
from .kernels.attention.cp.layout import aligned_document_lengths
from .multimodal import ImageFeatures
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
    slot: int
    real_length: int
    images: ImageFeatures | None

    @property
    def width(self) -> int:
        return self.stop - self.start

    def rows(self, value: Tensor) -> Tensor:
        return value.flatten(0, 1)[self.start : self.stop]


def _materialize(docs: list[_Document], packed: bool) -> Microbatch:
    def join(rows: list[Tensor]) -> Tensor:
        return torch.cat(rows).unsqueeze(0) if packed else torch.stack(rows)

    ids = [d.rows(d.source.input_ids) for d in docs]
    input_ids = join(ids)
    labels = [d.rows(t) for d in docs if (t := d.source.target_ids) is not None]
    # Sorting can isolate a single-token document with no successor.
    # Keep its backward call, explicitly ignoring the sole prediction.
    if not labels and input_ids.numel() == 1:
        labels = [torch.full_like(ids[0], IGNORE_INDEX)]
    masks = [d.source.loss_mask for d in docs]
    mask = None
    if any(m is not None for m in masks):
        mask = join(
            [
                d.rows(m) if m is not None else torch.ones_like(t, dtype=torch.bool)
                for d, m, t in zip(docs, masks, ids, strict=True)
            ]
        )
    adapter_slots = None
    if any(d.source.adapter_slots is not None for d in docs):
        adapter_slots = input_ids.new_tensor([d.slot for d in docs])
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
            real_lengths=tuple(d.real_length for d in docs),
        )
    images = (
        tuple(d.images for d in docs)
        if any(d.images is not None for d in docs)
        else None
    )
    return Microbatch(
        input_ids,
        mask,
        layout,
        adapter_slots,
        images=images,
        target_ids=join(labels) if labels else None,
        sr_seed=docs[0].source.sr_seed,
    )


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
    Replicas may own different documents; they agree on a backward-call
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
        slots = batch._slots or (0,) * len(widths)
        start = 0
        original.append(tuple(range(len(documents), len(documents) + len(widths))))
        real = batch.packed.real_lengths if batch.packed is not None else widths
        images = batch.images or (None,) * len(widths)
        for width, n, slot, doc in zip(widths, real, slots, images, strict=True):
            documents.append(_Document(batch, start, start + width, slot, n, doc))
            start += width

    packed = any(b.packed is not None for b in batches)
    ordered = all(a.slot <= b.slot for a, b in zip(documents, documents[1:]))
    packs = original
    if not ordered:
        order = sorted(range(len(documents)), key=lambda i: documents[i].slot)
        physical = aligned_document_lengths([d.width for d in documents], cp_alignment)
        cap = max(sum(physical[i] for i in pack) for pack in original)
        if packed:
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

    # A physical microbatch has one rounding seed and one target layout.
    def layout(batch: Microbatch) -> tuple[int | None, tuple[int, ...] | None]:
        targets = batch.target_ids
        return batch.sr_seed, None if targets is None else tuple(targets.shape[2:])

    if len({layout(b) for b in batches}) > 1:
        packs = [
            tuple(run)
            for pack in packs
            for _, run in groupby(pack, key=lambda i: layout(documents[i].source))
        ]
    count = len(packs)
    if group is not None:
        calls = torch.tensor(count, device=batches[0].input_ids.device)
        dist.all_reduce(calls, op=dist.ReduceOp.MAX, group=group)
        count = int(calls)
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
        ids = last.rows(last.source.input_ids)[:1].expand(1, 2).contiguous()
        slots = (
            ids.new_tensor([last.slot])
            if last.source.adapter_slots is not None
            else None
        )
        empty = Microbatch(
            ids,
            torch.zeros_like(ids, dtype=torch.bool),
            adapter_slots=slots,
            sr_seed=last.source.sr_seed,
        )
        result.extend([empty] * (count - len(result)))
        packs.extend([()] * (count - len(packs)))
    return result, packs
