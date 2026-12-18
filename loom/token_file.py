"""Read fixed or variable-length, independent pretokenized sequences."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heapreplace
from itertools import accumulate, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .engine import Microbatch, PackedDocuments
from .kernels.attention.cp.layout import aligned_document_lengths

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True)
class RaggedRows:
    tokens: ndarray
    offsets: ndarray
    loss_mask: ndarray | None = None

    def select(
        self, values: ndarray, start: int, stop: int, order: Sequence[int] | None
    ) -> torch.Tensor:
        if order is None:
            return torch.from_numpy(values[self.offsets[start] : self.offsets[stop]])
        return torch.cat(
            [
                torch.from_numpy(values[self.offsets[i] : self.offsets[i + 1]])
                for i in order[start:stop]
            ]
        )


def load_token_file(
    path: str | Path, seq_len: int | None = None
) -> tuple[RaggedRows | ndarray, dict[str, Any]]:
    import numpy as np

    path = Path(path)
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(source, np.lib.npyio.NpzFile):
        with source:
            if sorted(source.files) != ["offsets", "tokens"]:
                raise ValueError("--token-file .npz needs exactly tokens and offsets")
            tokens, offsets = source["tokens"], source["offsets"]
        if tokens.ndim != 1 or offsets.ndim != 1 or len(offsets) < 2:
            raise ValueError(
                "expected flat tokens and offsets with at least one sequence"
            )
        if offsets.dtype.kind != "i" or offsets.dtype.itemsize != 8:
            raise ValueError("offsets must be int64")
        if (
            offsets[0] != 0
            or offsets[-1] != tokens.size
            or (offsets < 0).any()
            or (offsets > tokens.size).any()
        ):
            raise ValueError("offsets must delimit the entire token array")
        lengths = np.diff(offsets)
        if lengths.min() < 2:
            raise ValueError("offsets must delimit sequences of at least two tokens")
        if seq_len is not None and lengths.max() > seq_len:
            raise ValueError("a corpus sequence exceeds --seq-len")
        rows = RaggedRows(tokens, offsets)
    else:
        rows = tokens = source
        if rows.ndim != 2 or not rows.shape[0] or rows.shape[1] < 2:
            raise ValueError(
                "--token-file must be a nonempty 2D matrix of sequences of length >= 2"
            )
        if seq_len is not None and rows.shape[1] != seq_len:
            raise ValueError(
                f"--seq-len {seq_len} does not match file width {rows.shape[1]}"
            )
    if tokens.dtype.kind != "i" or tokens.dtype.itemsize != 4:
        raise ValueError("--token-file must store int32 token IDs")

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {
        "kind": "token_file",
        "sha256": digest,
        "dtype": tokens.dtype.name,
        "shape": list(tokens.shape),
    }
    if isinstance(rows, RaggedRows):
        identity["format"] = "ragged_npz"
        identity["sequence_count"] = len(rows.offsets) - 1
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        if not isinstance(metadata, dict) or metadata.get("sha256") != digest:
            raise ValueError(f"{sidecar.name} SHA-256 does not match {path.name}")
        if "shape" in metadata and metadata["shape"] != list(tokens.shape):
            raise ValueError(f"{sidecar.name} shape does not match {path.name}")
        if "dtype" in metadata and np.dtype(metadata["dtype"]) != tokens.dtype:
            raise ValueError(f"{sidecar.name} dtype does not match {path.name}")
        # A ragged fixture with a verified manifest is one replayable batch.
        if isinstance(rows, RaggedRows):
            identity["real_input_tokens"] = tokens.size
        for key in (
            "dataset",
            "dataset_revision",
            "source_file",
            "tokenizer",
            "tokenizer_revision",
            "window_policy",
            "template_date",
            "min_seq_len",
            "max_seq_len",
            "seed",
        ):
            if key in metadata:
                identity[key] = metadata[key]
    return rows, identity


def plan_file_batches(
    shape: tuple[int, int],
    global_tokens: int | None,
    microbatches: int | None,
    microbatch_size: int,
    world_size: int,
    rank: int,
) -> tuple[list[tuple[int, ...]], tuple[int, int]]:
    available_rows, seq_len = shape
    if global_tokens is None:
        if microbatches is None:
            raise ValueError("specify global_tokens or microbatches")
        local_rows = microbatches * microbatch_size
    else:
        local_rows = min(available_rows, global_tokens // seq_len) // world_size
        if local_rows < 1:
            raise ValueError("--global-batch-tokens must fit one row per data rank")
    if local_rows * world_size > available_rows:
        raise ValueError(
            f"--token-file has {available_rows} rows, "
            f"but this step requests {local_rows * world_size}"
        )
    start = rank * local_rows
    layout = [
        (seq_len,) * min(microbatch_size, local_rows - offset)
        for offset in range(0, local_rows, microbatch_size)
    ]
    return layout, (start, start + local_rows)


def selected_ragged_rows(
    rows: RaggedRows,
    *,
    global_tokens: int | None,
    microbatches: int | None,
    microbatch_size: int,
    world_size: int,
) -> int:
    """Select a complete source prefix before assigning its documents to ranks."""
    offsets = rows.offsets
    if global_tokens is not None:
        total_rows = int(offsets.searchsorted(global_tokens, side="right")) - 1
        if total_rows < 1:
            raise ValueError("--global-batch-tokens must fit the first whole document")
    elif microbatches is None:
        total_rows = len(offsets) - 1
    else:
        total_rows = microbatches * microbatch_size * world_size
        if total_rows >= len(offsets):
            raise ValueError(
                f"--token-file has {len(offsets) - 1} rows, but this step requests {total_rows}"
            )
    return total_rows


def plan_ragged_batches(
    rows: RaggedRows,
    *,
    global_tokens: int | None,
    microbatches: int | None,
    microbatch_size: int,
    world_size: int,
    rank: int,
    context: int,
    pad_to_longest: bool,
    row_alignment: int = 1,
    document_order: Sequence[int] | None = None,
) -> tuple[list[tuple[int, ...]], list[int], tuple[int, int]]:
    """Plan whole ordered documents with equal backward-call counts across ranks."""
    import numpy as np

    if row_alignment < 1:
        raise ValueError("row alignment must be positive")
    total_rows = selected_ragged_rows(
        rows,
        global_tokens=global_tokens,
        microbatches=microbatches,
        microbatch_size=microbatch_size,
        world_size=world_size,
    )
    offsets = rows.offsets
    if document_order is not None:
        if sorted(document_order) != list(range(total_rows)):
            raise ValueError("document order must permute the selected source prefix")
        lengths = np.diff(offsets[: total_rows + 1])[list(document_order)]
        offsets = np.concatenate(([0], np.cumsum(lengths)))

    # Reserve at least one real row on each rank for every backward call.
    capacity = world_size * microbatch_size
    calls = (total_rows + capacity - 1) // capacity
    per_rank, extra = divmod(total_rows, world_size)
    if per_rank < calls:
        raise ValueError(
            "cannot split whole rows across ranks with equal nonempty backward-call counts; change --microbatch-size or world size"
        )
    row_count = per_rank + int(rank < extra)
    start = rank * per_rank + min(rank, extra)
    stop = start + row_count
    sizes = np.diff(offsets[start : stop + 1]).tolist()
    if max(sizes) > context:
        raise ValueError(
            "a selected document exceeds the sequence or packing token cap"
        )
    layout = []
    cursor = 0
    for calls_left in range(calls - 1, -1, -1):
        count = min(microbatch_size, row_count - cursor - calls_left)
        layout.append(tuple(sizes[cursor : cursor + count]))
        cursor += count
    widths = [max(sizes)] * calls if pad_to_longest else list(map(max, layout))
    return layout, list(aligned_document_lengths(widths, row_alignment)), (start, stop)


def file_microbatches(
    rows: ndarray | RaggedRows,
    layout: Sequence[Sequence[int]],
    start: int,
    vocab_size: int,
    device: torch.device | str,
    widths: Sequence[int] | None = None,
    pad_token_id: int = 0,
    *,
    packed_widths: Sequence[Sequence[int]] | None = None,
    position_limit: int | None = None,
    document_order: Sequence[int] | None = None,
) -> list[Microbatch]:
    tokens = rows.tokens if isinstance(rows, RaggedRows) else rows
    low, high = int(tokens.min()), int(tokens.max())
    if low < 0 or high >= vocab_size:
        raise ValueError(
            f"--token-file token IDs [{low}, {high}] exceed model vocabulary [0, {vocab_size})"
        )
    batches = []
    for i, lengths in enumerate(layout):
        stop = start + len(lengths)
        width = widths[i] if widths is not None else max(lengths)
        packed = None
        if isinstance(rows, RaggedRows):
            real = rows.select(tokens, start, stop, document_order).long()
            if packed_widths is not None:
                sizes = packed_widths[i]
                packed = PackedDocuments.from_lengths(
                    sizes, device, real_lengths=lengths
                )
                if position_limit is not None and max(sizes) > position_limit:
                    if max(lengths) > position_limit:
                        raise ValueError("a real document exceeds the position limit")
                    # Masked document padding can extend past a learned position table.
                    packed.position_ids.clamp_max_(position_limit - 1)
                mask = torch.cat(
                    [
                        torch.arange(n) < length
                        for length, n in zip(lengths, sizes, strict=True)
                    ]
                )[None, :]
            else:
                if position_limit is not None and width > position_limit:
                    if max(lengths) > position_limit:
                        raise ValueError("a real document exceeds the position limit")
                    # CP adds the final alignment positions on each rank and
                    # clamps those synthetic positions to the last physical ID.
                    width = position_limit
                mask = torch.arange(width) < torch.tensor(lengths)[:, None]
            if real.numel() == mask.numel():
                ids = real.view_as(mask)
            else:
                ids = torch.full(mask.shape, pad_token_id, dtype=torch.long)
                ids[mask] = real
            if rows.loss_mask is not None:
                targets = rows.select(rows.loss_mask, start, stop, document_order)
                mask = torch.zeros_like(mask).masked_scatter_(mask, targets)
        else:
            indices = (
                slice(start, stop)
                if document_order is None
                else list(document_order[start:stop])
            )
            ids = torch.from_numpy(rows[indices].astype("int64"))
            mask = torch.ones_like(ids, dtype=torch.bool)
        batches.append(Microbatch(ids.to(device), mask.to(device), packed))
        start = stop
    return batches


def _equalize_calls(spans: list[tuple[int, int]], calls: int) -> list[tuple[int, int]]:
    result = []
    splits = calls - len(spans)
    for start, stop in spans:
        cut = min(splits, stop - start - 1)
        result.extend((i, i + 1) for i in range(start, start + cut))
        result.append((start + cut, stop))
        splits -= cut
    return result


def _pack_boundaries(offsets: list[int], cap: int, world_size: int) -> list[int]:
    """Choose contiguous packs globally, with equal numbers of calls per rank."""
    docs = len(offsets) - 1
    # Greedy packing from the end gives the earliest document that fits in
    # each number of trailing packs, and the minimum pack count for the batch.
    earliest = [docs]
    while earliest[-1]:
        earliest.append(bisect_left(offsets, offsets[earliest[-1]] - cap))
    count = len(earliest) - 1
    count += -count % world_size
    if count > docs:
        return []

    # Cut near equal token intervals. Bound each cut so the current pack
    # fits and the suffix can still supply exactly the remaining calls.
    earliest.extend([0] * (count + 1 - len(earliest)))
    cuts = [0]
    for i in range(1, count):
        left = count - i
        lo = max(cuts[-1] + 1, earliest[left])
        hi = min(docs - left, bisect_right(offsets, offsets[cuts[-1]] + cap) - 1)
        target = offsets[-1] * i / count
        stop = bisect_left(offsets, target, lo, hi)
        if stop > lo and target - offsets[stop - 1] < offsets[stop] - target:
            stop -= 1
        cuts.append(stop)
    return [*cuts, docs]


def _pack_sizes(
    lengths: Sequence[int],
    widths: Sequence[int],
    cap: int,
    world_size: int,
    rank: int,
    alignment: int,
) -> tuple[int, ...]:
    if (
        len(lengths) == 0
        or len(lengths) != len(widths)
        or any(n < 2 or w < n for w, n in zip(widths, lengths, strict=True))
    ):
        raise ValueError(
            "packing requires a physical width covering each real document"
        )
    if alignment < 1 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid pack alignment, world size or rank")
    sizes = aligned_document_lengths(widths, alignment)
    cap -= cap % alignment
    if max(sizes) > cap:
        raise ValueError(
            f"--microbatch-tokens must fit the longest document ({max(sizes)}) "
            f"after rounding the cap down to a multiple of {alignment}"
        )
    if len(sizes) < world_size:
        raise ValueError(
            "packing requires at least one document per data-parallel rank"
        )
    return sizes


def pack_file_rows(
    lengths: Sequence[int],
    widths: Sequence[int],
    cap: int,
    world_size: int,
    rank: int,
    *,
    alignment: int = 1,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], tuple[int, int]]:
    """Pack the ordered batch globally, then give each DP rank contiguous packs."""
    sizes = _pack_sizes(lengths, widths, cap, world_size, rank, alignment)
    offsets = list(accumulate(sizes, initial=0))
    cuts = _pack_boundaries(offsets, cap, world_size)
    if not cuts:
        raise ValueError(
            "packed rank shards cannot provide equal nonempty backward-call counts within the budget; change --microbatch-tokens or world size"
        )
    calls = (len(cuts) - 1) // world_size
    start = rank * calls
    bounds = cuts[start : start + calls + 1]
    spans = list(pairwise(bounds))
    return (
        [tuple(lengths[a:b]) for a, b in spans],
        [tuple(sizes[a:b]) for a, b in spans],
        (bounds[0], bounds[-1]),
    )


def _balanced_packs(
    sizes: tuple[int, ...], cap: int, world_size: int
) -> list[list[int]] | None:
    # Never increase the call count or the sum of concurrent peak widths
    # relative to the existing ordered partition.
    offsets = list(accumulate(sizes, initial=0))
    cuts = _pack_boundaries(offsets, cap, world_size)
    hi = len(sizes) // world_size
    cost = (offsets[-1], hi + 1)
    if cuts:
        loads = [offsets[b] - offsets[a] for a, b in pairwise(cuts)]
        hi = len(loads) // world_size
        cost = (sum(max(loads[i::hi]) for i in range(hi)), hi)

    # Try the smallest number of calls allowed by the token budget first.
    # More calls may be needed because documents are indivisible.
    order = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    budget = cap * world_size
    lo = (offsets[-1] + budget - 1) // budget
    calls = lo
    best = None
    while lo <= hi:
        packs: list[list[int]] = [[] for _ in range(calls * world_size)]
        heap = [(0, i) for i in range(len(packs))]
        for doc in order:
            # Longest first, always into the lightest pack.
            load, i = heap[0]
            load += sizes[doc]
            if load > cap:
                lo = calls + 1
                break
            packs[i].append(doc)
            heapreplace(heap, (load, i))
        else:
            # Adjacent packs have similar widths and run at the same time.
            concurrent = sorted(heap, reverse=True)
            peak = sum(load for load, _ in concurrent[::world_size])
            # Preserve source order on ties, avoiding unnecessary gathers.
            if (peak, calls) < cost:
                cost = (peak, calls)
                best = [packs[i] for _, i in concurrent]
            hi = calls - 1
        calls = (lo + hi) // 2
    return best


def plan_packed_batches(
    lengths: Sequence[int],
    widths: Sequence[int],
    cap: int,
    world_size: int,
    rank: int,
    *,
    alignment: int = 1,
    preferred_alignment: int = 1,
    document_order: Sequence[int] | None = None,
) -> tuple[
    list[tuple[int, ...]], list[tuple[int, ...]], tuple[int, int], Sequence[int] | None
]:
    """Balance simultaneous packs unless an explicit adapter order was supplied."""

    def align(pack: tuple[int, ...]) -> tuple[int, ...]:
        # Keep pack membership fixed. Limit extra masked rows to 1/64 of
        # the pack so short documents do not pay for whole recurrent chunks.
        if preferred_alignment <= alignment:
            return pack
        if preferred_alignment % alignment:
            raise ValueError("preferred alignment must preserve required alignment")
        padded = aligned_document_lengths(pack, preferred_alignment)
        tokens = sum(pack)
        return padded if sum(padded) <= min(cap, tokens + tokens // 64) else pack

    if world_size > 1 and document_order is None:
        sizes = _pack_sizes(lengths, widths, cap, world_size, rank, alignment)
        packs = _balanced_packs(sizes, cap - cap % alignment, world_size)
        if packs is not None:
            local = packs[rank::world_size]
            order = [i for pack in local for i in pack]
            return (
                [tuple(lengths[i] for i in pack) for pack in local],
                [align(tuple(sizes[i] for i in pack)) for pack in local],
                (0, len(order)),
                order,
            )
    layout, physical, bounds = pack_file_rows(
        lengths, widths, cap, world_size, rank, alignment=alignment
    )
    return layout, [align(pack) for pack in physical], bounds, document_order
