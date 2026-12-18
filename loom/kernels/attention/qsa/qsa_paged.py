"""Compact four-token groups into document-local pages for indexed dQ."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _union(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return a | b


@triton.jit(do_not_specialize=["stride", "words"])
def _page_table(
    flags: tl.tensor,
    table: tl.tensor,
    lengths: tl.tensor,
    tiles: tl.tensor,
    stride: int,
    words: int,
    BLOCK: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    span = tiles + batch * 4
    base, end, first = tl.load(span), tl.load(span + 1), tl.load(span + 3)
    rows = base + tl.arange(0, 16)
    count = 0
    for start in range(0, tl.cdiv(first + 16, 128), BLOCK):
        col = start + tl.arange(0, BLOCK)
        masks = tl.load(
            flags + rows[:, None] * stride + col[None, :],
            (rows[:, None] < end) & (col[None, :] < stride),
            0,
        )
        union = tl.reduce(masks, 0, _union)
        page = start * 32 + tl.arange(0, BLOCK * 32)
        bits = tl.reshape(
            (union[:, None] >> tl.arange(0, 32)[None, :]) & 1, (BLOCK * 32,)
        )
        # Keep the entire diagonal so the bottom-right causal mask still
        # lines up after compaction, even for an unaligned CP prefix.
        live = (((bits != 0) | (page >= first // 4)) & (page * 4 < first + 16)).to(
            tl.int32
        )
        offset = count + tl.cumsum(live, 0) - 1
        physical = tl.where(page * 4 < first + (end - base), page, 0)
        tl.store(table + batch * words * 32 + offset, physical, live != 0)
        count += tl.sum(live, 0)
    tl.store(lengths + batch, 4 * count - ((-first) & 3))


@triton.jit(do_not_specialize=["stride", "words"])
def _page_mask(
    flags: tl.tensor,
    table: tl.tensor,
    lengths: tl.tensor,
    compact: tl.tensor,
    tiles: tl.tensor,
    stride: int,
    words: int,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    batch = pid // 4
    span = tiles + batch * 4
    end = tl.load(span + 1)
    rows = tl.load(span) + (pid % 4) * 4 + tl.arange(0, 4)
    packed = pid * 4 + tl.arange(0, 4)
    count = tl.cdiv(tl.load(lengths + batch), 4)
    for start in range(0, count, BLOCK):
        col = start + tl.arange(0, BLOCK)
        page = tl.load(table + batch * words * 32 + col, col < count, 0)
        mask = tl.load(
            flags + rows[:, None] * stride + page[None, :] // 32, rows[:, None] < end, 0
        )
        kept = ((mask >> (page[None, :] & 31)) & 1) * (col[None, :] < count).to(
            tl.int32
        )
        bits = tl.sum(tl.reshape(kept << (col[None, :] & 31), (4, BLOCK // 32, 32)), 2)
        word = start // 32 + tl.arange(0, BLOCK // 32)
        tl.store(
            compact + packed[:, None] * words + word[None, :],
            bits,
            word[None, :] * 32 < count,
        )


def compact_pages(flags: Tensor, tiles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return sorted page IDs, token lengths and remapped per-query masks.

    A tile spans 16 queries sharing the union of their selected four-token
    pages. At 8 query heads per KV head this fills 128 MMA rows.
    """
    batches = len(tiles)
    # The padded diagonal can extend up to 15 tokens past the last word.
    words = flags.size(1) + 1
    table = flags.new_zeros(batches, words * 32)
    lengths = flags.new_empty(batches)
    compact = flags.new_zeros(batches * 16, words)
    _page_table[(batches,)](flags, table, lengths, tiles, flags.stride(0), words, 256)
    _page_mask[(batches * 4,)](
        flags, table, lengths, compact, tiles, flags.stride(0), words, 1024
    )
    return table, lengths, compact
