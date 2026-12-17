"""Dropless expert placement for peer EP.

Implements MoonEP's largest-deficit transfer rule, extended to unequal token
counts and per-token adapters. We split work, leaving checkpoint owners fixed.
https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/planning.py#L645-L743
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ..triton_utils import next_power_of_2


@dataclass(frozen=True, slots=True)
class OwnerRows:
    """Map rows of each home expert to their physical location after balancing.

    Each document covers a range of logical rows, ordered by source then
    token. For row i, the executor is the first rank with prefix > i.
    Add that rank's base to i to address its activation buffers.
    """

    ends: Tensor  # [home expert, document], excluding padding
    prefix: Tensor  # [home expert, executor]
    base: Tensor  # [home expert, executor]


@dataclass(frozen=True, slots=True)
class Placement:
    """One executable rank and offset for every original route.

    Local experts occupy the first half of the execution bank. Guest experts
    occupy the second half in the same order as on their home rank.
    """

    dest: Tensor  # source slot -> executor:32 | padded row:32
    ends: Tensor  # local inclusive cumulative counts, expert then adapter
    replicas: Tensor  # [rank, local expert], global expert or -1
    rows: int
    # The exchange skips gaps between unequal senders. Local gathers
    # still need an in-bounds address for every physical slot in dest.
    published: Tensor | None = None
    owner: OwnerRows | None = None


def row_bound(max_routes: int, local_experts: int, alignment: int = 1) -> int:
    """One home and one borrowed group per local expert, each padded once."""
    if max_routes < 0 or min(local_experts, alignment) < 1:
        raise ValueError("Invalid route geometry")
    return (
        triton.cdiv(max_routes + 2 * local_experts * (alignment - 1), alignment)
        * alignment
    )


@triton.jit
def _pack_keys(
    Ids: tl.tensor,
    Slots: tl.tensor,
    LiveRoutes: tl.tensor,
    Keys: tl.tensor,
    N: tl.tensor,
    stride: tl.tensor,
    K: tl.constexpr,
    EXPERTS: tl.constexpr,
    ADAPTERS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(Ids + i, i < N, 0)
    # Reject invalid IDs before narrowing. Padding and invalid routes sort
    # after the last real group, so neither can alias an in-range key.
    valid = (key >= 0) & (key < EXPERTS)
    if Slots is not None:
        a = tl.load(Slots + (i // K) * stride, i < N, 0)
        valid = valid & (a >= 0) & (a < ADAPTERS)
        key = key.to(tl.int32) * ADAPTERS + a.to(tl.int32)
    if LiveRoutes is not None:
        valid = valid & (i < tl.load(LiveRoutes))
    tl.store(Keys + i, tl.where(valid, key, EXPERTS * ADAPTERS), i < N)


def _route_keys(
    ids: Tensor,
    experts: int,
    adapters: int,
    slots: Tensor | None,
    live_routes: Tensor | None,
) -> Tensor:
    # Reduce radix passes in the stable sort. Reserve one extra sentinel.
    groups = experts * adapters
    if slots is None:  # Input IDs already identify groups.
        experts, adapters = groups, 1
    dtype = (
        torch.uint8 if groups < 256 else torch.int16 if groups < 32768 else torch.int32
    )
    if ids.is_cuda:
        keys = ids.new_empty(ids.numel(), dtype=dtype)
        if ids.numel():
            _pack_keys[(triton.cdiv(ids.numel(), 256),)](
                ids.contiguous(),
                slots,
                live_routes,
                keys,
                ids.numel(),
                slots.stride(0) if slots is not None else 0,
                ids.size(1) if slots is not None else 1,
                experts,
                adapters,
                256,
            )
        return keys
    valid = (ids >= 0) & (ids < experts)
    if slots is not None:
        a = slots[:, None]
        valid &= (a >= 0) & (a < adapters)
        ids = ids * adapters + a
    valid = valid.flatten()
    if live_routes is not None:
        valid &= torch.arange(ids.numel()) < live_routes
    return torch.where(valid, ids.flatten(), groups).to(dtype)


@triton.jit
def _summarize(
    Histogram: tl.tensor,
    Starts: tl.tensor,
    AdapterEnds: tl.tensor,
    Offset: tl.tensor,
    rank: tl.tensor,
    GROUPS: tl.constexpr,
    WORLD: tl.constexpr,
    ADAPTERS: tl.constexpr,
    W: tl.constexpr,
    A: tl.constexpr,
) -> None:
    # One warp per expert. Within an expert, order by adapter, then source
    # rank, then input slot. The stable sort already supplies the last part.
    expert = tl.program_id(0)
    src = tl.arange(0, W)
    count = tl.full((), 0, tl.int32)
    for start_a in range(0, ADAPTERS, A):
        a = start_a + tl.arange(0, A)
        key = expert * ADAPTERS + a
        n = tl.load(
            Histogram + src[:, None] * GROUPS + key[None, :],
            (src[:, None] < WORLD) & (a[None, :] < ADAPTERS),
            0,
        )
        totals = tl.sum(n, 0)
        before = tl.sum(tl.where(src[:, None] < rank, n, 0), 0)
        ends = count + tl.cumsum(totals, 0)
        first = tl.load(Starts + key, a < ADAPTERS, 0)
        tl.store(AdapterEnds + key, ends, a < ADAPTERS)
        tl.store(Offset + key, before + (ends - totals) - first, a < ADAPTERS)
        count += tl.sum(totals, 0)


@triton.jit
def _allocate(
    Counts: tl.tensor,
    Donors: tl.tensor,
    Alloc: tl.tensor,
    ADAPTERS: tl.constexpr,
    WORLD: tl.constexpr,
    HOME: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
) -> None:
    # Every owner repeats the tiny rank-level calculation independently and
    # keeps only its own requests. No cross-program synchronization is needed.
    owner = tl.program_id(0)
    ranks = tl.arange(0, W)
    local = tl.arange(0, H)
    experts = ranks[:, None] * HOME + local[None, :]
    counts = tl.load(
        Counts + experts * ADAPTERS,
        (ranks[:, None] < WORLD) & (local[None, :] < HOME),
        0,
    )
    load = tl.sum(counts, 1)
    total = tl.sum(load, 0)
    target = total // WORLD + (ranks < total % WORLD).to(tl.int32)
    delta = tl.where(ranks < WORLD, load - target, 0)
    need = tl.full((W,), 0, tl.int32)
    source = tl.full((), -1, tl.int32)
    # Each donor has at least ceil(total / world) rows. Fill a receiver
    # completely, so it only needs replicas from one other rank. The donor
    # may become a receiver in a subsequent iteration.
    while tl.max(delta, 0) > 0:
        donor = tl.argmax(delta, 0)
        receiver = tl.argmin(delta, 0)
        take = -tl.min(delta, 0)
        need = tl.where((owner == donor) & (ranks == receiver), take, need)
        source = tl.where(owner == receiver, donor, source)
        delta = tl.where(
            ranks == receiver, 0, tl.where(ranks == donor, delta - take, delta)
        )
    tl.store(Donors + owner, source)
    expert = owner * HOME + local
    remaining = tl.load(Counts + expert * ADAPTERS, local < HOME, 0)
    # Each move exhausts one request or one expert, so every (expert,
    # executor) pair is written only once.
    while tl.max(need, 0) > 0:
        dst = tl.argmax(need, 0)
        src = tl.argmax(remaining, 0)
        take = tl.minimum(tl.max(need, 0), tl.max(remaining, 0))
        tl.store(Alloc + dst * (WORLD * HOME) + owner * HOME + src, take)
        need = tl.where(ranks == dst, need - take, need)
        remaining = tl.where(local == src, remaining - take, remaining)
    tl.store(Alloc + owner * (WORLD * HOME) + expert, remaining, local < HOME)


@triton.jit
def _layout(
    Alloc: tl.tensor,
    Prefix: tl.tensor,
    Donors: tl.tensor,
    Replica: tl.tensor,
    Base: tl.tensor,
    Ends: tl.tensor,
    AdapterEnds: tl.tensor,
    WORLD: tl.constexpr,
    HOME: tl.constexpr,
    ADAPTERS: tl.constexpr,
    ALIGN: tl.constexpr,
    rows: tl.tensor,
    rank: tl.tensor,
    H: tl.constexpr,
    A: tl.constexpr,
) -> None:
    dst = tl.program_id(0)
    donor = tl.load(Donors + dst)
    i = tl.arange(0, H)
    local = i % HOME
    guest = i >= HOME
    # Use the same lane within each bank for a replica and its home expert.
    valid = (i < 2 * HOME) & (~guest | (donor >= 0))
    expert = tl.where(guest, donor, dst) * HOME + local
    index = dst * (WORLD * HOME) + expert
    n = tl.load(Alloc + index, valid, 0)
    lo = tl.load(Prefix + index, valid, 0) - n
    size = tl.cdiv(n, ALIGN) * ALIGN
    end = tl.cumsum(size, 0)
    start = end - size
    tl.store(Base + index, start - lo, valid)
    tl.store(
        Replica + dst * HOME + local,
        tl.where(n > 0, expert, -1),
        guest & (i < 2 * HOME),
    )
    # Padding belongs to the last adapter in an expert. No adapter-specific
    # padding or expert replication is required.
    if dst == rank:
        tail = tl.where(i == 2 * HOME - 1, rows, end)
        for start_a in range(0, ADAPTERS, A):
            a = start_a + tl.arange(0, A)
            bounds = tl.load(
                AdapterEnds + expert[:, None] * ADAPTERS + a[None, :],
                valid[:, None] & (a[None, :] < ADAPTERS),
                0,
            )
            cumulative = start[:, None] + tl.minimum(
                n[:, None], tl.maximum(bounds - lo[:, None], 0)
            )
            cumulative = tl.where(a[None, :] == ADAPTERS - 1, tail[:, None], cumulative)
            tl.store(
                Ends + i[:, None] * ADAPTERS + a[None, :],
                cumulative,
                (i[:, None] < 2 * HOME) & (a[None, :] < ADAPTERS),
            )


@triton.jit
def _destinations(
    Keys: tl.tensor,
    Order: tl.tensor,
    Offset: tl.tensor,
    Prefix: tl.tensor,
    Base: tl.tensor,
    AdapterEnds: tl.tensor,
    Out: tl.tensor,
    Published: tl.tensor,
    Bound: tl.tensor,
    source: tl.tensor,
    N: tl.tensor,
    EXPERTS: tl.constexpr,
    ADAPTERS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    ROTATE: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(Keys + row, row < N, 0).to(tl.int32)
    slot = tl.load(Order + row, row < N, 0)
    live = (row < N) & (key >= 0) & (key < EXPERTS * ADAPTERS)
    expert = key // ADAPTERS
    ordinal = row + tl.load(Offset + key, live, 0)
    # Cumulative allocation of each expert in executor order.
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), WORLD - 1, tl.int32)
    for _ in tl.static_range(tl.constexpr((WORLD - 1).bit_length())):
        mid = (lo + hi) // 2
        upper = tl.load(Prefix + mid * EXPERTS + expert, live, 0)
        right = (lo < hi) & (ordinal >= upper)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    addr = lo * EXPERTS + expert
    pos = tl.load(Base + addr, live, 0) + ordinal
    if ROTATE:
        # Stagger simultaneous reads of a popular expert. The owner dW
        # kernel instead reads each slice in logical document order.
        begin = tl.load(Prefix + addr - EXPERTS, live & (lo > 0), 0)
        end = tl.load(Prefix + addr, live, 0)
        if ADAPTERS > 1:
            begin = tl.maximum(
                begin, tl.load(AdapterEnds + key - 1, live & (key % ADAPTERS != 0), 0)
            )
            end = tl.minimum(end, tl.load(AdapterEnds + key, live, 0))
        size = end - begin
        shift = lo * (size // WORLD)
        pos += tl.where(ordinal - begin < shift, size - shift, -shift)
    # Slots past the negotiated bound own unused local rows. Earlier gaps
    # have in-bounds gather addresses but must never be published.
    dest = tl.where(live, (lo.to(tl.int64) << 32) + pos, source + slot)
    tl.store(Out + slot, dest, row < N)
    if Published is not None:
        publish = live | (slot >= tl.load(Bound))
        tl.store(Published + slot, tl.where(publish, dest, -1), row < N)


def _cpu(
    histogram: Tensor,
    rank: int,
    order: Tensor,
    starts: Tensor,
    rows: int,
    adapters: int,
    alignment: int,
    bound: Tensor | None,
    owner_gradients: bool,
) -> Placement:
    """CPU/Gloo implementation, using the same lowest-index tie breaking."""
    world, groups = histogram.shape
    home = groups // (world * adapters)
    counts = histogram.sum(0).view(world, home, adapters)
    sizes = counts.sum(-1).tolist()
    loads = counts.sum((1, 2)).tolist()
    quota, extra = divmod(sum(loads), world)
    delta = [n - quota - (r < extra) for r, n in enumerate(loads)]
    needs = [[0] * world for _ in range(world)]
    while max(delta) > 0:
        donor, dst = delta.index(max(delta)), delta.index(min(delta))
        needs[donor][dst] = -delta[dst]
        delta[donor] += delta[dst]
        delta[dst] = 0

    # Each group records its global expert and how many rows to execute.
    banks = [[(-1, 0)] * (2 * home) for _ in range(world)]
    for owner, (local, need) in enumerate(zip(sizes, needs, strict=True)):
        while max(need) > 0:
            dst, expert = need.index(max(need)), local.index(max(local))
            take = min(need[dst], local[expert])
            banks[dst][home + expert] = (owner * home + expert, take)
            local[expert] -= take
            need[dst] -= take
        for i, n in enumerate(local):
            banks[owner][i] = (owner * home + i, n)

    # Intersect each contiguous work slice with the source's sorted keys.
    totals = counts.view(-1, adapters).tolist()
    origin = (starts[:-1] - histogram[:rank].sum(0)).tolist()
    boundaries = starts.tolist()
    offsets = [0] * (home * world)
    slots = torch.arange(order.numel())
    dest = slots + (rank << 32)
    ends = []
    allocated = histogram.new_zeros(home, world)
    base = torch.zeros_like(allocated)
    for dst, bank in enumerate(banks):
        row = 0
        for expert, n in bank:
            if expert < 0:
                if dst == rank:
                    ends.extend([row] * adapters)
                continue
            lo = offsets[expert]
            hi = lo + n
            offsets[expert] = hi
            if owner_gradients and expert // home == rank:
                allocated[expert % home, dst] = n
                base[expert % home, dst] = row - lo
            for a, size in enumerate(totals[expert]):
                start = max(lo, 0)
                count = max(0, min(hi, size) - start)
                key = expert * adapters + a
                first = origin[key] + start
                begin = max(boundaries[key], first)
                stop = min(boundaries[key + 1], first + count)
                if begin < stop:
                    shift = 0 if owner_gradients else dst * (count // world)
                    within = (torch.arange(begin, stop) - first - shift) % count
                    dest[order[begin:stop]] = (dst << 32) + row + within
                row += count
                lo, hi = lo - size, hi - size
                if dst == rank:
                    ends.append(row)
            row = (row + alignment - 1) // alignment * alignment
            if dst == rank:
                ends[-1] = row
    ends[-1] = rows
    replicas = [[expert for expert, _ in bank[home:]] for bank in banks]
    published = None
    if bound is not None:
        published = torch.where((slots < starts[-1]) | (slots >= bound), dest, -1)
    owner = None
    if owner_gradients:
        owner = OwnerRows(
            counts[rank].cumsum(1, dtype=torch.int32),
            allocated.cumsum(1, dtype=torch.int32),
            base,
        )
    return Placement(
        dest,
        torch.tensor(ends, dtype=torch.int32),
        torch.tensor(replicas),
        rows,
        published,
        owner,
    )


def _place(
    keys: Tensor,
    order: Tensor,
    starts: Tensor,
    histogram: Tensor,
    rank: int,
    rows: int,
    adapters: int,
    alignment: int,
    bound: Tensor | None = None,
    owner_gradients: bool = False,
) -> Placement:
    world, groups = histogram.shape
    home = groups // (world * adapters)
    if keys.device.type == "cpu":
        return _cpu(
            histogram,
            rank,
            order,
            starts,
            rows,
            adapters,
            alignment,
            bound,
            owner_gradients,
        )
    W = next_power_of_2(world)
    A = min(16, next_power_of_2(adapters))
    adapter_ends = histogram.new_empty(world * home, adapters)
    offset = histogram.new_empty(groups)
    _summarize[(world * home,)](
        histogram,
        starts,
        adapter_ends,
        offset,
        rank,
        groups,
        world,
        adapters,
        W,
        A,
        num_warps=1,
    )
    donors = histogram.new_empty(world)
    alloc = histogram.new_zeros(world, world * home)
    H = next_power_of_2(home)
    _allocate[(world,)](
        adapter_ends[:, -1],
        donors,
        alloc,
        adapters,
        world,
        home,
        W,
        H,
        num_warps=1,
    )
    prefix = alloc.cumsum(0, dtype=torch.int32)
    base = torch.empty_like(prefix)
    replicas = torch.empty((world, home), device=keys.device, dtype=torch.int64)
    ends = histogram.new_empty(2 * home * adapters)
    _layout[(world,)](
        alloc,
        prefix,
        donors,
        replicas,
        base,
        ends,
        adapter_ends,
        world,
        home,
        adapters,
        alignment,
        rows,
        rank,
        2 * H,
        A,
    )
    dest = torch.empty_like(order)
    published = torch.empty_like(order) if bound is not None else None
    if keys.numel():
        _destinations[(triton.cdiv(keys.numel(), 256),)](
            keys,
            order,
            offset,
            prefix,
            base,
            adapter_ends,
            dest,
            published,
            bound,
            rank << 32,
            keys.numel(),
            home * world,
            adapters,
            world,
            256,
            not owner_gradients,
        )
    owner = None
    if owner_gradients:
        # Keep only this rank's logical rows on the backward tape.
        local = slice(rank * home, (rank + 1) * home)
        owner = OwnerRows(
            adapter_ends[local].clone(),
            prefix[:, local].T.contiguous(),
            base[:, local].T.contiguous(),
        )
    return Placement(dest, ends, replicas, rows, published, owner)


def place_routes(
    ids: Tensor,
    experts: int,
    group: dist.ProcessGroup,
    max_routes: int,
    adapters: int = 1,
    alignment: int = 1,
    *,
    adapter_slots: Tensor | None = None,
    live_tokens: Tensor | None = None,
    max_tokens: Tensor | None = None,
    owner_gradients: bool = False,
) -> Placement:
    """Balance routes over an EP group.

    Supply [tokens, topk] expert IDs with per-token adapter_slots, or
    precomputed routing keys (expert * adapters + adapter).
    max_routes is the shared upper bound on source rows in this microbatch.
    Every rank executes floor(N / world) or ceil(N / world) of N real routes.
    Alignment rounds up expert spans once, even with multiple adapters.
    For a captured peer batch, live_tokens gives the local prefix length.
    Supply the negotiated max_tokens when ranks may differ. Slots between
    these lengths have no source to publish. Padding after the maximum stays
    on its own rank, extending only the final expert/adapter end.
    With owner_gradients, each adapter slot denotes a document. Keep the
    balanced execution slices in order and record their logical row ranges.
    """
    world = group.size()
    if max_routes < ids.numel():
        raise ValueError("expected a common EP bound covering every source's routes")
    if min(experts, adapters, alignment) < 1 or experts % world:
        raise ValueError("expected positive dimensions and evenly sharded experts")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert routing keys must be int32 or int64")
    if max_tokens is not None and live_tokens is None:
        raise ValueError("max_tokens requires live_tokens")
    rows = row_bound(max_routes, experts // world, alignment)
    groups = experts * adapters
    if max(rows * world, world * groups) >= 2**31:
        raise ValueError("EP offsets must fit signed int32")
    if adapter_slots is not None and (
        ids.ndim != 2
        or adapter_slots.shape != (ids.size(0),)
        or adapter_slots.dtype not in (torch.int32, torch.int64)
        or adapter_slots.device != ids.device
    ):
        raise ValueError("expected one integer adapter slot per source token")
    live_routes = None
    if live_tokens is not None:
        if (
            alignment != 1
            or ids.ndim != 2
            or ids.size(1) == 0
            or ids.numel() != max_routes
            or any(
                n.ndim != 0
                or n.dtype not in (torch.int32, torch.int64)
                or n.device != ids.device
                for n in (live_tokens, max_tokens)
                if n is not None
            )
        ):
            raise ValueError(
                "a live prefix requires a device integer scalar, "
                "alignment=1 and [capacity, topk] routes"
            )
        live_routes = live_tokens.long() * ids.size(1)
    keys = _route_keys(ids, experts, adapters, adapter_slots, live_routes)
    keys, order = keys.sort(stable=True)
    starts = torch.searchsorted(
        keys,
        torch.arange(groups + 1, device=ids.device, dtype=keys.dtype),
        out_int32=True,
    )
    counts = starts.diff()
    hist = counts.new_empty(world, counts.numel())
    dist.all_gather_single(hist.flatten(), counts, group=group)
    bound = None
    if live_routes is None:
        valid = starts[-1] == ids.numel()
    elif max_tokens is None:
        valid = (hist.sum(1) == live_routes).all()
    else:
        bound = max_tokens.long() * ids.size(1)
        valid = (starts[-1] == live_routes) & (hist.sum(1).max() == bound)
    torch._assert_async(
        valid,
        "Invalid route, unequal live prefixes or incorrect maximum",
    )
    return _place(
        keys,
        order,
        starts,
        hist,
        group.rank(),
        rows,
        adapters,
        alignment,
        bound,
        owner_gradients,
    )


@triton.jit
def _peer_sources(
    Dest: tl.tensor,
    Source: tl.tensor,
    RoutedKeys: tl.tensor,
    rows: tl.tensor,
    rank: tl.tensor,
    total: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if RoutedKeys is None:
        d = tl.load(Dest + i, i < total, -1)
    else:
        address = Dest + i.to(tl.int64) * 3
        d = tl.load(address, i < total, -1)
    src = ((i // rows).to(tl.int64) << 32) | (i % rows)
    row = d & 0xFFFFFFFF
    local = (d >> 32) == rank
    tl.store(Source + row, src, local)
    if RoutedKeys is not None:
        for k in tl.static_range(2):
            value = tl.load(address + 1 + k, local, 0)
            tl.store(RoutedKeys + row * 2 + k, value, local)


def peer_sources(
    dest: Tensor,
    rows: int,
    group: dist.ProcessGroup,
    *,
    route_keys: Tensor | None = None,
    routed_keys: Tensor | None = None,
) -> Tensor:
    """Invert the packed (executor, row) destinations on their owning rank.

    A captured peer write followed by a flag reduction can expose an incomplete
    table on Hopper. Gather the indices themselves so the local inverse depends
    directly on the collective that delivers every sender's entries. Send
    optional rounding keys alongside destinations in the same collective.
    """
    dest = dest.flatten()
    source = dest.new_full((rows,), -1)
    if route_keys is not None or routed_keys is not None:
        if (
            route_keys is None
            or routed_keys is None
            or route_keys.shape != (dest.numel(), 2)
            or routed_keys.shape != (rows, 2)
            or route_keys.device != dest.device
            or routed_keys.device != dest.device
            or route_keys.dtype != torch.int64
            or routed_keys.dtype != torch.int64
            or not routed_keys.is_contiguous()
        ):
            raise ValueError("expected a pair of int64 keys per source and routed row")
        routed_keys.zero_()
        dest = torch.cat((dest[:, None], route_keys), dim=1).flatten()
    if rows:
        capacity = rows * (3 if route_keys is not None else 1)
        if dest.numel() < capacity:
            dest = F.pad(dest, (0, capacity - dest.numel()), value=-1)
        total = rows * group.size()
        routes = dest.new_empty(capacity * group.size())
        dist.all_gather_single(routes, dest.contiguous(), group=group)
        _peer_sources[(triton.cdiv(total, 256),)](
            routes, source, routed_keys, rows, group.rank(), total, 256
        )
    return source
