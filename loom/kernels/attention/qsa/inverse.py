"""Invert indexed attention's four-key mask for deterministic dK and dV."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["stride", "words"])
def _page_ranks(
    flags: tl.tensor, ranks: tl.tensor, stride: int, words: int, BLOCK: tl.constexpr
) -> None:
    """Number of selected pages before each 128-key mask word."""
    row = tl.program_id(0).to(tl.int64)
    rank = 0
    for start in range(0, words, BLOCK):
        col = start + tl.arange(0, BLOCK)
        bits = tl.load(flags + row * stride + col, col < words, 0)
        count = libdevice.popc(bits)
        tl.store(
            ranks + row * words + col, rank + tl.cumsum(count, 0) - count, col < words
        )
        rank += tl.sum(count, 0)


@triton.jit(do_not_specialize=["queries", "stride", "capacity"])
def _inverse(
    words: tl.tensor,
    ranks: tl.tensor,
    bases: tl.tensor,
    rows: tl.tensor,
    counts: tl.tensor,
    queries: int,
    ranges: tl.tensor,
    stride: int,
    capacity: int,
    TILE: tl.constexpr,
    CHUNK: tl.constexpr,
) -> None:
    tile, chunk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    start = chunk * CHUNK
    span = ranges + tile * 5
    offset = tl.load(span)
    nq, nk = tl.load(span + 1), tl.load(span + 3)
    prefix = nk - nq
    key = tl.load(span + 4)
    count = 0
    if (start < nq) & (key < prefix + start + CHUNK):
        query = start + tl.arange(0, CHUNK)
        word = tl.load(
            words + (key // 128).to(tl.int64) * stride + offset + query, query < nq, 0
        )
        # The dense prefix has all its bits set. Trim even partially visible
        # tiles to the causal boundary. dQ zeroes the final group's masked tokens.
        groups = tl.minimum(
            tl.maximum((query + prefix) // 4 + 1 - key // 4, 0), TILE // 4
        )
        bits = (word >> ((key // 4) % 32)) & ((1 << groups) - 1)
        live = (bits != 0).to(tl.int32)
        position = tl.cumsum(live, 0) - 1
        count = tl.sum(live, 0)
        base = tile * queries + start
        # The upper half of a word follows every selected lower page.
        rank = tl.load(
            ranks + (key // 128).to(tl.int64) * stride + offset + query,
            query < nq,
            0,
        )
        rank += tl.where(key % 128 == 0, 0, libdevice.popc(word & 0xFFFF))
        tl.store(bases + base + position, rank, bits != 0)
        # A supplied selection bound must cover all visible pages.
        end = tl.where(bits != 0, rank + libdevice.popc(bits), 0)
        count = tl.where(tl.max(end, 0) <= capacity, count, -1)
        tl.store(rows + base + position, (query - start) | (bits << 16), bits != 0)
    tl.store(counts + tile * tl.num_programs(1) + chunk, count)


def inverse(
    flags: Tensor, ranges: Tensor, max_q: int, chunk: int, *, capacity: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return compact query lists and lengths per key tile and query chunk.

    Each list starts at rows[tile_id, chunk_id * chunk]. The low 16 bits
    address the query within its chunk. Each high bit selects four keys in the tile.
    Fixed capacities keep the dispatch independent of device-side counts.
    """
    assert flags.dtype == torch.int32
    assert 0 < chunk <= 65536 and chunk & (chunk - 1) == 0
    tiles, chunks = len(ranges), triton.cdiv(max_q, chunk)
    rows = flags.new_empty((tiles, max_q))
    counts = flags.new_empty((tiles, chunks))
    ranks = flags.new_empty(flags.shape)
    bases = flags.new_empty(rows.shape)
    _page_ranks[(len(flags),)](flags, ranks, flags.stride(0), flags.size(1), 256)
    ranks = ranks.T.contiguous()
    _inverse[(tiles, chunks)](
        flags.T.contiguous(),
        ranks,
        bases,
        rows,
        counts,
        max_q,
        ranges,
        len(flags),
        capacity,
        64,
        chunk,
    )
    torch._assert_async(counts.amin() >= 0, "QSA mask exceeds the selection budget")
    return rows, counts, bases
