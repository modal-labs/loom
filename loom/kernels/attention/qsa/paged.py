"""Compact four-token groups into document-local pages for indexed forward and dQ."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def _union(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return a | b


@triton.jit
def _prefix(size: tl.tensor) -> tl.tensor:
    """Set the low bits of a word up to a clamped page boundary."""
    return tl.where(size >= 32, -1, ~(-1 << (tl.maximum(size, 0) & 31)))


@triton.jit(do_not_specialize=["stride", "words"])
def _page_table(
    flags: tl.tensor,
    table: tl.tensor,
    lengths: tl.tensor,
    tiles: tl.tensor,
    stride: int,
    words: int,
    PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # The page table for a 1M CP8 prefix exceeds 2**31 entries. Widen
    # addresses before multiplying by strides, keeping the IDs in int32.
    batch = tl.program_id(0).to(tl.int64)
    span = tiles + batch * 4
    base, end, first = tl.load(span), tl.load(span + 1), tl.load(span + 3)
    rows = base + tl.arange(0, 16)
    count = 0
    for start in range(0, tl.cdiv(first + 16, 128), BLOCK):
        col = start + tl.arange(0, BLOCK)
        masks = tl.load(
            flags + rows[:, None].to(tl.int64) * stride + col[None, :],
            (rows[:, None] < end) & (col[None, :] < words - 1),
            0,
        )
        union = tl.reduce(masks, 0, _union)
        if PAGES == 4:
            # Forward keeps an entire 16-key fragment if any page is selected.
            union = union | (union >> 1)
            groups = (union | (union >> 2)) & 0x11111111
            union = (groups.to(tl.uint32) * 15).to(tl.int32)
        # Keep the diagonal aligned to the fragment even at a partial CP prefix.
        lo = first // (4 * PAGES) * PAGES - col * 32
        hi = tl.cdiv(first + 16, 4 * PAGES) * PAGES - col * 32
        bits = (union | ~_prefix(lo)) & _prefix(hi)
        # Scan one count per mask word, then rank the pages within it.
        sizes = libdevice.popc(bits)
        offsets = count + tl.cumsum(sizes, 0) - sizes
        bit = tl.arange(0, 32)
        live = (bits[:, None] >> bit[None, :]) & 1
        offset = offsets[:, None] + libdevice.popc(
            bits[:, None] & ~(-1 << bit[None, :])
        )
        page = col[:, None] * 32 + bit[None, :]
        physical = tl.where(page * 4 < first + (end - base), page, 0)
        tl.store(table + batch * words * 32 + offset, physical, live != 0)
        count += tl.sum(sizes, 0)
    # The final 64-key load reads all 16 page IDs, including masked lanes.
    tail = count + tl.arange(0, 16)
    tl.store(table + batch * words * 32 + tail, 0, tail < tl.cdiv(count, 16) * 16)
    tl.store(lengths + batch, 4 * count - ((-first) & (4 * PAGES - 1)))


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
    batch = (pid // 4).to(tl.int64)
    span = tiles + batch * 4
    end = tl.load(span + 1)
    rows = tl.load(span) + (pid % 4) * 4 + tl.arange(0, 4)
    packed = pid * 4 + tl.arange(0, 4)
    count = tl.cdiv(tl.load(lengths + batch), 4)
    for start in range(0, count, BLOCK):
        col = start + tl.arange(0, BLOCK)
        page = tl.load(table + batch * words * 32 + col, col < count, 0)
        mask = tl.load(
            flags + rows[:, None].to(tl.int64) * stride + page[None, :] // 32,
            rows[:, None] < end,
            0,
        )
        kept = ((mask >> (page[None, :] & 31)) & 1) * (col[None, :] < count).to(
            tl.int32
        )
        bits = tl.sum(tl.reshape(kept << (col[None, :] & 31), (4, BLOCK // 32, 32)), 2)
        word = start // 32 + tl.arange(0, BLOCK // 32)
        tl.store(
            compact + packed[:, None].to(tl.int64) * words + word[None, :],
            bits,
            word[None, :] * 32 < count,
        )


def compact_pages(
    flags: Tensor, tiles: Tensor, *, pages_per_fragment: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return sorted page IDs, token lengths and remapped per-query masks.

    A tile spans 16 queries sharing the union of their selected four-token
    pages. At 8 query heads per KV head this fills 128 MMA rows.
    """
    assert pages_per_fragment in (1, 4)
    batches = len(tiles)
    # The padded diagonal can extend up to 15 tokens past the last word.
    words = flags.size(1) + 1
    table = flags.new_empty(batches, words * 32)
    lengths = flags.new_empty(batches)
    compact = flags.new_empty(batches * 16, words)
    _page_table[(batches,)](
        flags, table, lengths, tiles, flags.stride(0), words, pages_per_fragment, 128
    )
    _page_mask[(batches * 4,)](
        flags, table, lengths, compact, tiles, flags.stride(0), words, 256
    )
    return table, lengths, compact
