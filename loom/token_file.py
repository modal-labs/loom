"""Read fixed or variable-length, independent pretokenized sequences."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from itertools import accumulate, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .engine import Microbatch, PackedDocuments
from .kernels.cp_layout import aligned_document_lengths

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


@dataclass
class _PaddedBatch:
    lengths: tuple[int, ...]
    width: int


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
        if isinstance(rows, RaggedRows):
            # Early corpus manifests called the padded capacity global_batch_tokens.
            capacity = metadata.get(
                "padded_batch_tokens", metadata.get("global_batch_tokens")
            )
            if capacity is not None:
                identity["padded_batch_tokens"] = capacity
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
    microbatches: int,
    microbatch_size: int,
    world_size: int,
    rank: int,
) -> tuple[list[tuple[int, ...]], tuple[int, int]]:
    available_rows, seq_len = shape
    if global_tokens is None:
        local_rows = microbatches * microbatch_size
    else:
        local_rows, remainder = divmod(global_tokens, seq_len * world_size)
        if remainder or local_rows < 1:
            raise ValueError(
                "--token-file requires a global token budget that splits into "
                "whole rows evenly across data-parallel ranks"
            )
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


def _padding_columns(limits: dict[int, int], tokens: int) -> dict[int, int] | None:
    """Find an exact number of extra columns for each distinct batch row count."""
    costs = sorted(limits, reverse=True)

    @cache
    def choose(i: int, remaining: int) -> tuple[int, ...] | None:
        cost = costs[i]
        most = min(remaining // cost, limits[cost])
        if i == len(costs) - 1:
            return (most,) if most * cost == remaining else None
        # Skip choices that leave more tokens than all smaller blocks can fit.
        rest_capacity = sum(c * limits[c] for c in costs[i + 1 :])
        least = max(0, (remaining - rest_capacity + cost - 1) // cost)
        for columns in range(most, least - 1, -1):
            rest = choose(i + 1, remaining - columns * cost)
            if rest is not None:
                return (columns, *rest)
        return None

    result = choose(0, tokens)
    return dict(zip(costs, result, strict=True)) if result is not None else None


_DensePlan = list[tuple[list[_PaddedBatch], tuple[int, int]]]


def _pad_dense_plan(
    plan: _DensePlan,
    padded_tokens: int,
    physical_cap: int,
    row_alignment: int,
    pad_to_longest: bool,
) -> str | None:
    groups = [batch for batches, _ in plan for batch in batches]
    physical = sum(len(batch.lengths) * batch.width for batch in groups)
    remaining = padded_tokens - physical
    if remaining < 0:
        return f"rows with microbatch padding need {physical} tokens, over --padded-batch-tokens {padded_tokens}"
    # Each aligned increment costs row_alignment tokens per row. Keep widths equal on each
    # rank when --pad-to-longest was requested.
    blocks = (
        [batches for batches, _ in plan] if pad_to_longest else [[b] for b in groups]
    )
    columns = [(sum(len(b.lengths) for b in block), block) for block in blocks]
    limits = Counter()
    for count, block in columns:
        limits[count] += (physical_cap - block[0].width) // row_alignment
    allocation = _padding_columns(limits, remaining // row_alignment)
    if allocation is None:
        return f"cannot place {remaining} padding tokens within the context cap using these microbatches; try --microbatch-size 1 or a larger context"
    # Use the widest available slack first to pad as few blocks as possible.
    columns.sort(key=lambda item: item[1][0].width)
    for count, block in columns:
        extra_columns = min(
            (physical_cap - block[0].width) // row_alignment, allocation[count]
        )
        for batch in block:
            batch.width += extra_columns * row_alignment
        allocation[count] -= extra_columns
    return None


def _split_dense_rows(
    plan: _DensePlan, alignment: int, cap: int, budget: int
) -> _DensePlan:
    """Use each row's minimum width and retain equal backward counts across DP."""
    result = []
    min_rows = min(stop - start for _, (start, stop) in plan)
    pairs = {}
    for worker, (batches, bounds) in enumerate(plan):
        rows = [
            _PaddedBatch((n,), n + (-n) % alignment)
            for batch in batches
            for n in batch.lengths
        ]
        result.append((rows, bounds))
        if len(rows) > min_rows:
            # Balanced contiguous shards differ by at most one document. Keep
            # the adjacent pair with the lowest extra padding on larger shards.
            costs = [abs(left.width - right.width) for left, right in pairwise(rows)]
            pairs[worker] = costs.index(min(costs))

    # A pair consumes two positions for every added column. An odd number
    # of unfilled columns below full capacity needs a singleton with room.
    if (cap * sum(len(rows) for rows, _ in result) - budget) // alignment % 2:
        if not any(
            row.width < cap
            and i not in (pairs.get(worker, -2), pairs.get(worker, -2) + 1)
            for worker, (rows, _) in enumerate(result)
            for i, row in enumerate(rows)
        ):
            options = []
            for worker, i in pairs.items():
                rows = result[worker][0]
                low = sum(row.width < cap for row in rows)
                previous = abs(rows[i].width - rows[i + 1].width)
                for j, (left, right) in enumerate(pairwise(rows)):
                    if low > int(left.width < cap) + int(right.width < cap):
                        options.append(
                            (abs(left.width - right.width) - previous, worker, j)
                        )
            if options:
                _, worker, j = min(options)
                pairs[worker] = j
    for worker, i in pairs.items():
        rows = result[worker][0]
        left, right = rows[i : i + 2]
        rows[i : i + 2] = [
            _PaddedBatch(left.lengths + right.lengths, max(left.width, right.width))
        ]
    return result


def _merge_dense_rows(plan: _DensePlan, limit: int) -> _DensePlan:
    """Recover wider dense batches where equal physical widths add no padding."""
    compact = []
    for batches, _ in plan:
        widths = [b.width for b in batches for _ in b.lengths]
        spans = []
        for i, width in enumerate(widths):
            if spans and width == widths[i - 1] and i - spans[-1][0] < limit:
                spans[-1] = (spans[-1][0], i + 1)
            else:
                spans.append((i, i + 1))
        compact.append((spans, widths))
    calls = max(len(spans) for spans, _ in compact)
    result = []
    for (spans, widths), (batches, bounds) in zip(compact, plan, strict=True):
        lengths = tuple(n for b in batches for n in b.lengths)
        groups = [
            _PaddedBatch(lengths[a:b], widths[a])
            for a, b in _equalize_calls(spans, calls)
        ]
        result.append((groups, bounds))
    return result


def selected_ragged_rows(
    rows: RaggedRows,
    *,
    global_tokens: int | None,
    padded_tokens: int | None,
    microbatches: int,
    microbatch_size: int,
    world_size: int,
) -> int:
    """Select a complete source prefix before assigning its documents to ranks."""
    offsets = rows.offsets
    if padded_tokens is not None:
        total_rows = len(offsets) - 1
    elif global_tokens is not None:
        total_rows = int(offsets.searchsorted(global_tokens))
        if total_rows == len(offsets) or offsets[total_rows] != global_tokens:
            raise ValueError(
                "--global-batch-tokens must match a whole-row prefix of the file"
            )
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
    padded_tokens: int | None,
    microbatches: int,
    microbatch_size: int,
    world_size: int,
    rank: int,
    context: int,
    pad_to_longest: bool,
    defer_packed_padding: bool = False,
    row_alignment: int = 1,
    document_order: Sequence[int] | None = None,
) -> tuple[list[tuple[int, ...]], list[int], tuple[int, int]]:
    """Plan whole ordered documents with equal backward-call counts across ranks."""
    import numpy as np

    if row_alignment < 1 or (row_alignment != 1 and defer_packed_padding):
        raise ValueError(
            "use a positive dense row alignment or defer padding to the packer"
        )
    physical_cap = context + (-context) % row_alignment
    total_rows = selected_ragged_rows(
        rows,
        global_tokens=global_tokens,
        padded_tokens=padded_tokens,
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
    plan = []
    cursor = 0
    for worker in range(world_size):
        row_count = per_rank + int(worker < extra)
        start = cursor
        batches = []
        for calls_left in range(calls - 1, -1, -1):
            count = min(microbatch_size, row_count - calls_left)
            lengths = (
                offsets[cursor + 1 : cursor + count + 1]
                - offsets[cursor : cursor + count]
            )
            batches.append(_PaddedBatch(tuple(lengths.tolist()), int(lengths.max())))
            cursor += count
            row_count -= count
        if pad_to_longest:
            width = max(batch.width for batch in batches)
            for batch in batches:
                batch.width = width
        if any(batch.width > context for batch in batches):
            raise ValueError(
                "a selected document exceeds the sequence or packing token cap"
            )
        for batch in batches:
            batch.width += (-batch.width) % row_alignment
        plan.append((batches, (start, cursor)))

    if padded_tokens is not None and not defer_packed_padding:
        if padded_tokens % row_alignment:
            raise ValueError(
                f"--padded-batch-tokens must be a multiple of {row_alignment} for CP-aligned rows"
            )
        error = _pad_dense_plan(
            plan, padded_tokens, physical_cap, row_alignment, pad_to_longest
        )
        if error and document_order is not None and not pad_to_longest:
            # Mixing short and long documents in a dense rectangular call can
            # exceed a previously feasible budget after global adapter sorting.
            plan = _split_dense_rows(plan, row_alignment, physical_cap, padded_tokens)
            error = _pad_dense_plan(
                plan, padded_tokens, physical_cap, row_alignment, False
            )
            if error is None:
                plan = _merge_dense_rows(plan, microbatch_size)
        if error:
            raise ValueError(error)
    batches, span = plan[rank]
    return [b.lengths for b in batches], [b.width for b in batches], span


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


def pack_file_rows(
    lengths: Sequence[int],
    widths: Sequence[int],
    cap: int,
    world_size: int,
    rank: int,
    *,
    alignment: int = 1,
    padded_tokens: int | None = None,
    keep_doc_padding: bool = False,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], tuple[int, int]]:
    """Pack whole documents in order with equal numbers of backward calls per DP rank.

    Align every document before forming packs so that each CP rank owns two
    equal chunks of every document. Extra budget is placed at pack tails in
    alignment-sized increments. keep_doc_padding retains --pad-to-longest floors.
    """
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
    floors = widths if alignment == 1 or keep_doc_padding else lengths
    sizes = aligned_document_lengths(floors, alignment)
    cap -= cap % alignment
    if max(sizes) > cap:
        raise ValueError(
            f"--microbatch-tokens must fit the longest document ({max(sizes)}) "
            f"after rounding the cap down to a multiple of {alignment}"
        )
    if (
        alignment > 1
        and padded_tokens is None
        and not keep_doc_padding
        and sum(widths) > sum(lengths)
    ):
        padded_tokens = sum(widths)
    if padded_tokens is not None and padded_tokens % alignment:
        raise ValueError(
            f"--padded-batch-tokens must be a multiple of {alignment} for aligned packs"
        )
    if padded_tokens is not None and sum(sizes) > padded_tokens:
        raise ValueError(
            f"aligned documents require {sum(sizes)} physical tokens; "
            "increase --padded-batch-tokens or reduce the parallel degree"
        )
    local_rows, extra = divmod(len(sizes), world_size)
    if not local_rows:
        raise ValueError(
            "packing requires at least one document per data-parallel rank"
        )
    offsets = list(accumulate(sizes, initial=0))
    plans = []
    for worker in range(world_size):
        start = worker * local_rows + min(worker, extra)
        stop = start + local_rows + int(worker < extra)
        spans = []
        i = start
        while i < stop:
            j = bisect_right(offsets, offsets[i] + cap, i + 1, stop + 1) - 1
            spans.append((i, j))
            i = j
        plans.append(spans)
    calls = max(map(len, plans))
    if padded_tokens is not None:
        capacity = cap * world_size
        calls = max(calls, (padded_tokens + capacity - 1) // capacity)
    if calls > local_rows:
        raise ValueError(
            "packed rank shards cannot provide equal nonempty backward-call counts within the budget; change --microbatch-tokens or world size"
        )
    spans_by_rank = [_equalize_calls(plan, calls) for plan in plans]
    remaining = 0 if padded_tokens is None else padded_tokens - offsets[-1]
    result = []
    for groups in spans_by_rank:
        physical_docs = []
        for a, b in groups:
            extra = min(remaining, cap - (offsets[b] - offsets[a]))
            remaining -= extra
            physical_docs.append((*sizes[a : b - 1], sizes[b - 1] + extra))
        result.append(physical_docs)
    spans = spans_by_rank[rank]
    return (
        [tuple(lengths[a:b]) for a, b in spans],
        result[rank],
        (spans[0][0], spans[-1][1]),
    )
