"""Physical document lengths and query ownership for context parallelism."""

from __future__ import annotations

from collections.abc import Sequence


def aligned_document_lengths(lengths: Sequence[int], alignment: int) -> tuple[int, ...]:
    """Round each document up independently, preserving document boundaries."""
    if alignment < 1 or any(n < 1 for n in lengths):
        raise ValueError("document lengths and alignment must be positive")
    return tuple(n + (-n % alignment) for n in lengths)


def document_zigzag_spans(
    documents: Sequence[int], cp: int, rank: int
) -> tuple[tuple[int, int], ...]:
    """Global query intervals in local token order: early then late for each document."""
    if cp < 1 or not 0 <= rank < cp or not documents:
        raise ValueError("expected a nonempty document pack and a valid CP rank")
    if cp == 1:
        return ((0, sum(documents)),)
    spans = []
    start = 0
    for length in documents:
        chunk, remainder = divmod(length, 2 * cp)
        if remainder or chunk < 1:
            raise ValueError(
                "each physical document length must be divisible by 2 × CP"
            )
        end = start + length
        spans.append((start + rank * chunk, start + (rank + 1) * chunk))
        spans.append((end - (rank + 1) * chunk, end - rank * chunk))
        start = end
    return tuple(spans)
