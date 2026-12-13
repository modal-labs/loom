"""Invert indexed attention's four-key mask for deterministic dK and dV."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["queries", "prefix"])
def _inverse(
    words: tl.tensor,
    rows: tl.tensor,
    counts: tl.tensor,
    queries: int,
    prefix: int,
    TILE: tl.constexpr,
    CHUNK: tl.constexpr,
) -> None:
    tile, chunk = tl.program_id(0), tl.program_id(1)
    start = chunk * CHUNK
    key = tile * TILE
    count = 0
    if key < prefix + start + CHUNK:
        query = start + tl.arange(0, CHUNK)
        word = tl.load(words + (key // 128) * queries + query, query < queries, 0)
        # The dense prefix has all its bits set. Trim even partially visible
        # tiles to the causal boundary. dKV masks the final group's tokens.
        groups = tl.minimum(
            tl.maximum((query + prefix) // 4 + 1 - key // 4, 0), TILE // 4
        )
        bits = (word >> ((key // 4) % 32)) & ((1 << groups) - 1)
        live = (bits != 0).to(tl.int32)
        position = tl.cumsum(live, 0) - 1
        count = tl.sum(live, 0)
        base = tile.to(tl.int64) * queries + start
        tl.store(rows + base + position, (query - start) | (bits << 16), bits != 0)
    tl.store(counts + tile * tl.num_programs(1) + chunk, count)


def inverse(flags: Tensor, nk: int, tile: int, chunk: int) -> tuple[Tensor, Tensor]:
    """Return compact query lists and lengths per key tile and query chunk.

    Each list starts at rows[tile_id, chunk_id * chunk]. The low 16 bits
    address the query within its chunk. Each high bit selects four keys in the tile.
    Fixed capacities keep the dispatch independent of device-side counts.
    """
    nq, words = flags.shape
    assert 0 < nq <= nk and words >= triton.cdiv(nk, 128)
    assert flags.dtype == torch.int32 and tile in (16, 32, 64)
    assert 0 < chunk <= 65536 and chunk & (chunk - 1) == 0
    tiles, chunks = triton.cdiv(nk, tile), triton.cdiv(nq, chunk)
    rows = flags.new_empty((tiles, nq))
    counts = flags.new_empty((tiles, chunks))
    _inverse[(tiles, chunks)](
        flags.T.contiguous(), rows, counts, nq, nk - nq, tile, chunk
    )
    return rows, counts
