"""Deterministic dKV with quarter-group incidence masks and one record per key."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from loom.kernels.triton_utils import next_power_of_2


class Meta(NamedTuple):
    """Group-major lookup and its transposed, key-major reduction order.

    Counts exclude alignment padding. Key buckets follow Gray code order
    with no internal padding. Masks hold the OR
    of active quarters in each aligned tile of 256 records in the low
    four bits. Higher bits hold the tile's query group.
    Only lookup[:starts[-1]] and order[offsets[0]:offsets[-1]] are live.
    Reserving the upper bound avoids copying a size from GPU to host.
    """

    lookup: Tensor
    counts: Tensor
    starts: Tensor
    order: Tensor
    offsets: Tensor
    masks: Tensor
    active: Tensor


@triton.jit
def _word_bit(key: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    # Consecutive selected IDs otherwise contend on a single atomic word.
    # Transpose each small key tile before assigning bits, preserving one
    # deterministic slot per (group,key). The reverse map stays key-major.
    word = (key // 256) * 8 + (key & 7)
    bit = 1 << ((key // 8) & 31)
    return word, bit


@triton.jit
def _mark(
    ID: tl.tensor,
    Rows: tl.tensor,
    Cols: tl.tensor,
    Owner: tl.tensor,
    WIDTH: tl.constexpr,
    NW: tl.constexpr,
    MW: tl.constexpr,
    B: tl.constexpr,
) -> None:
    g = tl.program_id(0) // tl.cdiv(WIDTH, B)
    j = tl.program_id(0) % tl.cdiv(WIDTH, B) * B + tl.arange(0, B)
    pos = g * WIDTH + j
    key = tl.load(ID + pos, j < WIDTH, -1)
    word, bit = _word_bit(key)
    # Each quarter owns a row. All quarters set the same parent
    # bit in the transposed bitmap when they share a key.
    quarter = j // (WIDTH // 4)
    before = tl.atomic_or(
        Rows + (4 * g + quarter) * NW + word, bit, key >= 0, sem="relaxed"
    )
    first = (key >= 0) & ((before & bit) == 0)
    tl.atomic_or(Cols + key * MW + g // 32, 1 << (g & 31), first, sem="relaxed")
    tl.store(Owner + pos, first, j < WIDTH)


@triton.jit
def _prefix(
    Rows: tl.tensor,
    Rank: tl.tensor,
    Counts: tl.tensor,
    NW: tl.constexpr,
    B: tl.constexpr,
) -> None:
    mask = tl.program_id(0) % 15 + 1
    g = tl.program_id(0) // 15
    j = tl.arange(0, B)
    bits = tl.full((B,), -1, tl.int32)
    for i in tl.static_range(4):
        quarter = tl.load(Rows + (4 * g + i) * NW + j, j < NW, 0)
        bits = bits & tl.where((mask & (1 << i)) != 0, quarter, ~quarter)
    n = libdevice.popc(bits)
    tl.store(Rank + tl.program_id(0) * NW + j, tl.cumsum(n, 0) - n, j < NW)
    tl.store(Counts + tl.program_id(0), tl.sum(n, 0))


@triton.jit
def _pop(
    Cols: tl.tensor,
    Out: tl.tensor,
    Active: tl.tensor,
    keys: tl.tensor,
    MW: tl.constexpr,
    PW: tl.constexpr,
    B: tl.constexpr,
) -> None:
    # The popcount pass already visits every key. Compact nonempty rows
    # into a work queue and reuse the existing per-key reduction order.
    key = tl.program_id(0) * B + tl.arange(0, B)
    word = tl.arange(0, PW)
    j = key[:, None] * MW + word[None, :]
    mask = (key[:, None] < keys) & (word[None, :] < MW)
    bits = tl.load(Cols + j, mask, 0)
    counts = libdevice.popc(bits)
    tl.store(Out + j, counts, mask)
    live = (tl.sum(counts, 1) > 0).to(tl.int32)
    n = tl.sum(live, 0)
    if n > 0:
        # Each key has one owner. Queue order does not affect any sum.
        head = tl.atomic_add(Active, n, sem="relaxed")
        tl.store(Active + head + tl.cumsum(live, 0), key, live != 0)


@triton.jit
def _starts(
    Counts: tl.tensor,
    Starts: tl.tensor,
    NG: tl.constexpr,
    WIDTH: tl.constexpr,
    ALIGN: tl.constexpr,
    B: tl.constexpr,
) -> None:
    j = tl.arange(0, B)
    if ALIGN > 0:
        k = tl.arange(0, 16)
        bins = tl.load(
            Counts + j[:, None] * 15 + k[None, :],
            (j[:, None] < NG) & (k[None, :] < 15),
            0,
        )
        n = tl.sum(bins, 1)
        end = tl.cumsum(tl.cdiv(n, ALIGN) * ALIGN, 0)
    else:
        end = (j + 1) * WIDTH
    tl.store(Starts + 1 + j, end, j < NG)
    tl.store(Starts, 0)


@triton.jit
def _buckets(
    Counts: tl.tensor,
    Starts: tl.tensor,
    Base: tl.tensor,
    Masks: tl.tensor,
    Totals: tl.tensor,
    B: tl.constexpr,
) -> None:
    g = tl.program_id(0)
    start = tl.load(Starts + g)
    size = tl.load(Starts + g + 1) - start
    tile = tl.arange(0, B)
    bits = tl.full((B,), 0, tl.int32)
    offset = 0
    # Reflected Gray order changes only one quarter at a boundary.
    for i in tl.static_range(1, 16):
        mask = i ^ (i >> 1)
        n = tl.load(Counts + 15 * g + mask - 1)
        tl.store(Base + 15 * g + mask - 1, offset)
        hit = (n > 0) & (offset < 256 * (tile + 1)) & (offset + n > 256 * tile)
        bits = bits | tl.where(hit, mask, 0)
        offset += n
    tl.store(Totals + g, offset)
    tl.store(Masks + start // 256 + tile, (g << 4) | bits, 256 * tile < size)


@triton.jit
def _index(
    ID: tl.tensor,
    Rows: tl.tensor,
    Rank: tl.tensor,
    Cols: tl.tensor,
    End: tl.tensor,
    Owner: tl.tensor,
    Starts: tl.tensor,
    Base: tl.tensor,
    Lookup: tl.tensor,
    Order: tl.tensor,
    G: tl.constexpr,
    K: tl.constexpr,
    NW: tl.constexpr,
    MW: tl.constexpr,
    B: tl.constexpr,
) -> None:
    g = tl.program_id(0) // tl.cdiv(G * K, B)
    j = tl.program_id(0) % tl.cdiv(G * K, B) * B + tl.arange(0, B)
    pos = g * (G * K) + j
    start = tl.load(Starts + g)
    key = tl.load(ID + pos, j < G * K, -1)
    first = tl.load(Owner + pos, j < G * K, 0).to(tl.int1)
    word, bit = _word_bit(key)
    b = key * MW + g // 32
    mask = tl.full((B,), 0, tl.int32)
    bits = tl.full((B,), -1, tl.int32)
    for i in tl.static_range(4):
        quarter = tl.load(Rows + (4 * g + i) * NW + word, key >= 0, 0)
        match = (quarter & bit) != 0
        mask = mask | tl.where(match, 1 << i, 0)
        bits = bits & tl.where(match, quarter, ~quarter)
    # Reverse order is written by the first participating quarter.
    first = first & ((mask & (-mask)) == (1 << (j // (G * K // 4))))
    bucket = 15 * g + mask - 1
    base = tl.load(Base + bucket, key >= 0, 0)
    count = base + tl.load(Rank + bucket * NW + word, key >= 0, 0)
    groups = tl.load(Cols + b, first, 0)
    end = tl.load(End + b, first, 0)
    slot = start + count + libdevice.popc(bits & (bit - 1))
    # Columns use an inclusive scan of all bitmap words, so subtract
    # the number of remaining groups in this word (including this one).
    reverse = end - libdevice.popc(groups & (-1 << (g & 31)))
    tl.store(Lookup + slot * G + j // K, pos, key >= 0)
    tl.store(Order + reverse, slot, first)


@triton.jit
def _clear(
    Lookup: tl.tensor,
    Starts: tl.tensor,
    NG: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
) -> None:
    start = tl.program_id(0) * B
    size = tl.load(Starts + NG) * G
    if start < size:
        i = start + tl.arange(0, B)
        tl.store(Lookup + i, -1, i < size)


@triton.jit
def _lower_bound(
    order: tl.tensor, left: tl.tensor, right: tl.tensor, target: tl.tensor
) -> tl.tensor:
    # For one key the reverse map lists packed rows in increasing group order.
    while left < right:
        mid = (left + right) // 2
        before = tl.load(order + mid) < target
        left = tl.where(before, mid + 1, left)
        right = tl.where(before, right, mid)
    return left


@triton.jit
def _fold_key(
    Offsets: tl.tensor,
    Order: tl.tensor,
    Records: tl.tensor,
    DKV: tl.tensor,
    key: tl.tensor,
    start: tl.tensor,
    stop: tl.tensor,
    size: tl.tensor,
    D: tl.constexpr,
    C: tl.constexpr,
    STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
) -> None:
    # Each CTA owns one key. Keep the latent and RoPE tail in separate
    # vectors to avoid a second CTA that would repeat the same index loads.
    begin = tl.load(Offsets + key * STRIDE)
    end = tl.load(Offsets + (key + 1) * STRIDE)
    if not FIRST:
        begin = _lower_bound(Order, begin, end, start)
    if stop < size:
        end = _lower_bound(Order, begin, end, stop)
    if begin < end:
        body = tl.arange(0, C)
        acc = tl.full((C,), 0.0, tl.float32)
        if D > C:
            tail = C + tl.arange(0, D - C)
            extra = tl.full((D - C,), 0.0, tl.float32)
        for pos in range(begin, end):
            record = tl.load(Order + pos).to(tl.int64)
            row = Records + (record - start) * D
            acc += tl.load(row + body)
            if D > C:
                extra += tl.load(row + tail)
        dst = DKV + key * D
        tl.store(dst + body, tl.load(dst + body) + acc)
        if D > C:
            tl.store(dst + tail, tl.load(dst + tail) + extra)


@triton.jit
def _fold(
    Offsets: tl.tensor,
    Order: tl.tensor,
    Records: tl.tensor,
    DKV: tl.tensor,
    Size: tl.tensor,
    start: tl.tensor,
    stop: tl.tensor,
    Active: tl.tensor,
    D: tl.constexpr,
    C: tl.constexpr,
    STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
) -> None:
    size = tl.load(Size)
    if start < size:
        count = tl.load(Active)
        for i in range(tl.program_id(0), count, tl.num_programs(0)):
            key = tl.load(Active + 1 + i)
            _fold_key(
                Offsets,
                Order,
                Records,
                DKV,
                key,
                start,
                stop,
                size,
                D,
                C,
                STRIDE,
                FIRST,
            )


@triton.jit
def _split_duplicates(
    Keys: tl.tensor,
    Perm: tl.tensor,
    Sorted: tl.tensor,
    Lookup: tl.tensor,
    Counts: tl.tensor,
    G: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
) -> None:
    # In a stable sort equal keys are ordered by query. Split a duplicate
    # into a new record so that every lookup slot still has one writer.
    g = tl.program_id(0)
    j = tl.arange(0, B)
    pos = g * (G * K) + j
    key = tl.load(Keys + pos, j < G * K, -1)
    prev = tl.load(Keys + pos - 1, (j > 0) & (j < G * K), -1)
    src = tl.load(Perm + pos, j < G * K, 0).to(tl.int32)
    last = tl.load(Perm + pos - 1, (j > 0) & (j < G * K), -1).to(tl.int32)
    start = (key >= 0) & ((key != prev) | (src // K == last // K))
    rank = tl.cumsum(start.to(tl.int32), 0) - 1
    row = g * (G * K) + rank
    tl.store(Sorted + row, key, start)
    tl.store(Lookup + row * G + src // K, g * (G * K) + src, key >= 0)
    tl.store(Counts + g, tl.sum(start.to(tl.int32), 0))


def _generic(index: Tensor, group: int, keys: int) -> Meta:
    t, k = index.shape
    ng = t // group
    width = group * k
    ids, perm = index.view(ng, width).sort(dim=-1, stable=True)
    union = index.new_full((index.numel(),), -1)
    lookup = index.new_full((index.numel(), group), -1)
    counts = index.new_empty((ng,))
    starts = torch.arange(ng + 1, device=index.device, dtype=torch.int32) * width
    _split_duplicates[(ng,)](
        ids, perm, union, lookup, counts, group, k, next_power_of_2(width), num_warps=8
    )
    ordered, order = union.sort(stable=True)
    targets = torch.arange(keys + 1, device=index.device, dtype=torch.int32)
    offsets = torch.searchsorted(ordered, targets, out_int32=True)
    # Sorting does not cluster keys by quarter. Visit every query in the
    # group, and let the -1 lookups fill absent coefficients with zeros.
    tile = torch.arange(
        triton.cdiv(index.numel(), 256), device=index.device, dtype=torch.int32
    )
    masks = ((tile // triton.cdiv(width, 256)) << 4) | 15
    active = torch.arange(-1, keys, dtype=torch.int32, device=index.device)
    active[0] = keys
    return Meta(lookup, counts, starts, order, offsets, masks, active)


def prepare(
    index: Tensor, group: int, keys: int, *, block: int = 0, unique: bool = True
) -> Meta:
    """Index a padded chunk of int32 IDs without synchronizing with the host.

    Set unique=True only for selectors that never repeat a valid key in a
    query row. For these selectors a bitmap per group suffices. Popcount
    scans in key and group order produce a stable reduction order.
    Positive block sizes align compacted group starts in units of records.
    The generic path and block=0 use the fixed group stride G*K.
    """
    t, k = index.shape
    if not index.is_contiguous() or index.dtype != torch.int32:
        raise ValueError("Expected a contiguous int32 index matrix")
    if group < 1 or t % group or (block and group * k % block):
        raise ValueError("Pad query rows to groups and group slots to whole blocks")
    ng = t // group
    n = t * k
    width = group * k
    if not unique or group % 4 or width % 256 or block % 256:
        return _generic(index, group, keys)
    # Store both orientations of the group-by-key incidence matrix in
    # packed words. Group ranks reset on each row. Key ranks scan the entire
    # transpose, giving contiguous ranges for the final reduction.
    nw = triton.cdiv(keys, 256) * 8
    mw = triton.cdiv(ng, 32)
    rows = index.new_zeros((ng, 4, nw))
    cols = index.new_zeros((keys, mw))
    owner = torch.empty_like(index, dtype=torch.bool)
    rank = index.new_empty((ng, 15, nw))
    counts = index.new_empty((ng, 15))
    base = torch.empty_like(counts)
    totals = index.new_empty((ng,))
    masks = index.new_empty((n // 256,))
    starts = index.new_empty((ng + 1,))
    lookup = index.new_empty((n, group))
    order = index.new_empty((n,))
    pop = torch.empty_like(cols)
    offsets = index.new_zeros((cols.numel() + 1,))
    grid = (ng * triton.cdiv(width, 512),)
    _mark[grid](index, rows, cols, owner, width, nw, mw, 512)
    _prefix[(ng * 15,)](rows, rank, counts, nw, next_power_of_2(nw), num_warps=8)
    _starts[(1,)](counts, starts, ng, width, block, next_power_of_2(ng))
    _buckets[(ng,)](counts, starts, base, masks, totals, next_power_of_2(width // 256))
    _clear[(triton.cdiv(n * group, 16384),)](lookup, starts, ng, group, 16384)
    active = index.new_zeros((keys + 1,))
    pw = next_power_of_2(mw)
    tile = max(32, 1024 // pw)
    _pop[(triton.cdiv(keys, tile),)](cols, pop, active, keys, mw, pw, tile)
    torch.cumsum(pop.view(-1), 0, dtype=torch.int32, out=offsets[1:])
    _index[grid](
        index,
        rows,
        rank,
        cols,
        offsets[1:],
        owner,
        starts,
        base,
        lookup,
        order,
        group,
        k,
        nw,
        mw,
        512,
    )
    return Meta(lookup, totals, starts, order, offsets[::mw], masks, active)


def fold(meta: Meta, records: Tensor, dkv: Tensor, start: int = 0) -> None:
    """Add the packed rows covered by this pass to the FP32 accumulator."""
    d = records.shape[1]
    c = 1 << (d.bit_length() - 1)
    if d != c and next_power_of_2(d - c) != d - c:
        raise ValueError(
            "Expected a power-of-two latent and optional power-of-two tail"
        )
    grid = min(len(dkv), 2048 if start else 32768)
    _fold[(grid,)](
        meta.offsets,
        meta.order,
        records,
        dkv,
        meta.starts[-1:],
        start,
        start + len(records),
        meta.active,
        d,
        c,
        meta.offsets.stride(0),
        start == 0,
        num_warps=4,
    )
