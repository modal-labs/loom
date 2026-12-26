"""Select the highest scoring Qwen sparse attention groups in bounded workspace."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...triton_utils import next_power_of_2


@triton.jit(do_not_specialize=["rows", "table_rows"])
def _qsa_prepare(
    x: tl.tensor,
    gain: tl.tensor,
    cos: tl.tensor,
    sin: tl.tensor,
    out: tl.tensor,
    rows: int,
    table_rows: int,
    eps: float,
    STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    POOL: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    token = row // HEADS
    col = tl.arange(0, DIM)[None, :]
    src = x + token.to(tl.int64) * POOL * STRIDE + (row % HEADS) * DIM + col
    z = tl.load(src, row < rows, 0.0).to(tl.float32)
    if POOL > 1:
        for i in tl.static_range(1, POOL):
            z += tl.load(src + i * STRIDE, row < rows, 0.0).to(tl.float32)
        z = (z / POOL).to(tl.bfloat16).to(tl.float32)

    # Match PyTorch's four consecutive FP32 terms per lane for 128-wide
    # RMSNorm. Even a one-bit difference can change a discrete top-k.
    even, odd = tl.split(tl.reshape(z * z, (BLOCK, DIM // 2, 2)))
    a, c = tl.split(tl.reshape(even, (BLOCK, DIM // 4, 2)))
    b, d = tl.split(tl.reshape(odd, (BLOCK, DIM // 4, 2)))
    inv = tl.rsqrt(tl.sum(a + b + c + d, 1) / DIM + eps)
    weight = 1.0 + tl.load(gain + col).to(tl.float32)
    y = (z * inv[:, None] * weight).to(tl.bfloat16)

    table = (token % table_rows).to(tl.int64) * ROTARY + col
    c0 = tl.load(cos + table, col < ROTARY, 1.0)
    s0 = tl.load(sin + table, col < ROTARY, 0.0)
    partner = tl.gather(y, tl.broadcast_to(col ^ (ROTARY // 2), (BLOCK, DIM)), axis=1)
    rotated = y * c0 + tl.where(col < ROTARY // 2, -partner, partner) * s0
    tl.store(
        out + row.to(tl.int64) * DIM + col,
        tl.where(col < ROTARY, rotated, y),
        row < rows,
    )


def prepare_index(
    x: Tensor,
    gain: Tensor,
    eps: float,
    rotary: tuple[Tensor, Tensor],
    *,
    pool_keys: bool = False,
) -> Tensor:
    """Normalize and rotate strided [T,H,D] index queries or four-token key means."""
    tokens, heads, dim = x.shape
    cos, sin = rotary
    width = cos.size(-1)
    pool = 4 if pool_keys else 1
    assert x.dtype == cos.dtype == sin.dtype == torch.bfloat16
    assert x.stride(-1) == 1 and x.stride(-2) == dim and tokens % pool == 0
    assert cos.shape == sin.shape and cos.is_contiguous() and sin.is_contiguous()
    assert dim >= 4 and dim == next_power_of_2(dim)
    assert 2 <= width <= dim and width == next_power_of_2(width)
    out = x.new_empty((tokens // pool, heads, dim))
    rows = out.size(0) * heads
    _qsa_prepare[(triton.cdiv(rows, 4),)](
        x,
        gain,
        cos,
        sin,
        out,
        rows,
        cos.numel() // width,
        eps,
        x.stride(0),
        heads,
        dim,
        width,
        pool,
        4,
        # Round each BF16 rotary product separately.
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _qsa_windows(
    tiles: tl.tensor,
    q: tl.tensor,
    padded: tl.tensor,
    starts: tl.tensor,
    ends: tl.tensor,
    HEADS: tl.constexpr,
) -> None:
    tile = tiles + 4 * tl.program_id(0)
    i = tl.arange(0, 32)
    row = tl.program_id(0) * 32 + i
    live = i < tl.load(tile + 1)
    count = (tl.load(tile + 3) + i + 1) // 4
    # FlashTopK takes 32 heads. Only write the live heads into the zeroed buffer.
    base = tl.load(tile + 2)
    col = tl.arange(0, next_power_of_2(HEADS) * 128)
    src = tl.load(tile).to(tl.int64) + i
    x = tl.load(
        q + src[:, None] * (HEADS * 128) + col[None, :],
        live[:, None] & (col[None, :] < HEADS * 128),
        0,
    )
    tl.store(padded + row[:, None] * (32 * 128) + col[None, :], x)
    tl.store(starts + row, base)
    tl.store(ends + row, tl.where(live, base + count, base))


@triton.jit(do_not_specialize=["words"])
def _qsa_pack(
    ids: tl.tensor,
    flags: tl.tensor,
    tiles: tl.tensor,
    starts: tl.tensor,
    ends: tl.tensor,
    words: int,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    tile = tiles + 4 * (row // 32)
    if row % 32 >= tl.load(tile + 1):
        return
    dst = flags + (tl.load(tile).to(tl.int64) + row % 32) * words
    word = tl.arange(0, BLOCK)
    tl.store(dst + word, 0, word < words)
    tl.debug_barrier()
    # Each CTA owns a row. OR is order independent, so winners need no
    # position sort. Include the open group for the causal tail.
    base = tl.load(starts + row)
    i = tl.arange(0, next_power_of_2(K + 1))
    group = tl.load(ids + row * K + i, i < K, 0) - base
    group = tl.where(i == K, tl.load(ends + row) - base, group)
    tl.atomic_or(
        dst + (group >> 5),
        1 << (group & 31),
        mask=(i <= K) & (group >= 0) & ((group >> 5) < words),
        sem="relaxed",
        scope="cta",
    )


@lru_cache(maxsize=16)
def _tiles(
    lengths: tuple[tuple[int, int], ...], budget: int, device: torch.device
) -> Tensor:
    """Schedule one CTA per 32 live queries without crossing a prefix."""
    tiles = []
    query = key = 0
    for nq, nk in lengths:
        prefix = nk - nq
        first = max(0, 4 * (budget + 1) - 1 - prefix)
        for start in range(first, nq, 32):
            tiles.append((query + start, min(32, nq - start), key, prefix + start))
        query += nq
        key += nk // 4
    return torch.tensor(tiles, dtype=torch.int32, device="cpu").to(
        device, non_blocking=True
    )


def select_groups(
    q: Tensor,
    keys: Tensor,
    flags: Tensor,
    lengths: tuple[tuple[int, int], ...],
    budget: int,
) -> None:
    """Fill the packed four-token group mask. Dense prefixes retain their initial ones."""
    from flashtopk import Selector

    assert q.is_contiguous() and keys.is_contiguous() and flags.is_contiguous()
    _, heads, dim = q.shape
    assert heads <= 32 and dim == 128 and q.dtype == keys.dtype == torch.bfloat16
    tiles = _tiles(lengths, budget, q.device)
    if not len(tiles):
        return

    # Always use FlashTopK's scoring and tie order, independent of pack length.
    # Bound the candidate workspace to about 1 GiB and reuse it across chunks.
    chunk = min(len(tiles), 8192 // 32)
    rows = chunk * 32
    starts = tiles.new_empty(rows)
    ends = tiles.new_empty(rows)
    ids = tiles.new_empty((rows, budget))
    padded = q.new_zeros((rows, 32, dim))
    weights = q.new_zeros((rows, 32), dtype=torch.float32)
    weights[:, :heads] = 1
    words = flags.size(1)
    with torch.cuda.device(q.device):
        selector = Selector(topk=budget, dtype=q.dtype, device=q.device)
        for batch in tiles.split(chunk):
            n = len(batch) * 32
            _qsa_windows[(len(batch),)](batch, q, padded, starts, ends, heads)
            selector.run(
                padded[:n], keys, weights[:n], starts[:n], ends[:n], out=ids[:n]
            )
            _qsa_pack[(n,)](
                ids, flags, batch, starts, ends, words, budget, next_power_of_2(words)
            )
