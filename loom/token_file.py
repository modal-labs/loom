"""Read fixed or variable-length, independent pretokenized sequences."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .engine import Microbatch, PackedDocuments

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True)
class RaggedRows:
    tokens: ndarray
    offsets: ndarray


@dataclass
class _PaddedBatch:
    lengths: tuple[int, ...]
    width: int


def load_token_file(path, seq_len=None):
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
    shape, global_tokens, microbatches, microbatch_size, world_size, rank
):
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


def _padding_columns(limits, tokens):
    """Find an exact number of extra columns for each distinct batch row count."""
    costs = sorted(limits, reverse=True)

    @cache
    def choose(i, remaining):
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


def plan_ragged_batches(
    rows,
    *,
    global_tokens,
    padded_tokens,
    microbatches,
    microbatch_size,
    world_size,
    rank,
    context,
    pad_to_longest,
):
    """Replay whole rows in source order with equal backward-call counts across ranks."""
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
        plan.append((batches, (start, cursor)))

    if padded_tokens is not None:
        groups = [batch for batches, _ in plan for batch in batches]
        physical = sum(len(batch.lengths) * batch.width for batch in groups)
        remaining = padded_tokens - physical
        if remaining < 0:
            raise ValueError(
                f"rows with microbatch padding need {physical} tokens, over --padded-batch-tokens {padded_tokens}"
            )
        # Each new column costs one token per row. Keep widths equal on each
        # rank when --pad-to-longest was requested.
        blocks = (
            [batches for batches, _ in plan]
            if pad_to_longest
            else [[b] for b in groups]
        )
        columns = [(sum(len(b.lengths) for b in block), block) for block in blocks]
        limits = Counter()
        for count, block in columns:
            limits[count] += context - block[0].width
        allocation = _padding_columns(limits, remaining)
        if allocation is None:
            raise ValueError(
                f"cannot place {remaining} padding tokens within the context cap using these microbatches; try --microbatch-size 1 or a larger context"
            )
        # Use the widest available slack first to pad as few blocks as possible.
        columns.sort(key=lambda item: item[1][0].width)
        for count, block in columns:
            extra_columns = min(context - block[0].width, allocation[count])
            for batch in block:
                batch.width += extra_columns
            allocation[count] -= extra_columns
    batches, span = plan[rank]
    return [b.lengths for b in batches], [b.width for b in batches], span


def file_microbatches(
    rows,
    layout,
    start,
    vocab_size,
    device,
    widths=None,
    pad_token_id=0,
    *,
    packed_widths=None,
):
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
            begin, end = rows.offsets[start], rows.offsets[stop]
            real = torch.from_numpy(tokens[begin:end].astype("int64"))
            if packed_widths is not None:
                sizes = packed_widths[i]
                packed = PackedDocuments.from_lengths(sizes, device)
                mask = torch.cat(
                    [
                        torch.arange(n) < length
                        for length, n in zip(lengths, sizes, strict=True)
                    ]
                )[None, :]
            else:
                mask = torch.arange(width) < torch.tensor(lengths)[:, None]
            if real.numel() == mask.numel():
                ids = real.view_as(mask)
            else:
                ids = torch.full(mask.shape, pad_token_id, dtype=torch.long)
                ids[mask] = real
        else:
            ids = torch.from_numpy(rows[start:stop].astype("int64"))
            mask = torch.ones_like(ids, dtype=torch.bool)
        batches.append(Microbatch(ids.to(device), mask.to(device), packed))
        start = stop
    return batches


def pack_file_rows(lengths, widths, cap, world_size, rank):
    """Pack contiguous documents, splitting groups at boundaries for equal DDP calls."""
    if max(widths) > cap:
        raise ValueError(
            f"--pack-tokens must fit the longest physical document ({max(widths)})"
        )
    local_rows, extra = divmod(len(widths), world_size)
    if not local_rows:
        raise ValueError(
            "packing requires at least one document per data-parallel rank"
        )
    plans = []
    for worker in range(world_size):
        start = worker * local_rows + min(worker, extra)
        stop = start + local_rows + int(worker < extra)
        spans = []
        first, tokens = start, 0
        for i in range(start, stop):
            if tokens + widths[i] > cap:
                spans.append((first, i))
                first, tokens = i, 0
            tokens += widths[i]
        plans.append([*spans, (first, stop)])
    calls = max(len(plan) for plan in plans)
    if calls > local_rows:
        raise ValueError(
            "packed rank shards cannot provide equal nonempty backward-call counts; change --pack-tokens or world size"
        )
    plan = plans[rank]
    splits = calls - len(plan)
    spans = []
    for first, stop in plan:
        cut = min(splits, stop - first - 1)
        spans.extend((i, i + 1) for i in range(first, first + cut))
        spans.append((first + cut, stop))
        splits -= cut
    return (
        [tuple(lengths[a:b]) for a, b in spans],
        [tuple(widths[a:b]) for a, b in spans],
        (spans[0][0], spans[-1][1]),
    )
