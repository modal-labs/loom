"""Check expert placement and live-route agreement across EP ranks."""

from __future__ import annotations

from itertools import batched
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from .placement import (
    Placement,
    _place,
    _route_keys,
    peer_sources,
    place_routes,
)


def _reference(ids: list[Tensor], home: int, adapters: int) -> list[Placement]:
    """Assign individual routes in adapter, sender, slot order."""
    world = len(ids)
    rows = max(map(len, ids))
    routes: list[list[tuple[int, int, int]]] = [[] for _ in range(world * home)]
    for src, keys in enumerate(ids):
        for slot, key in enumerate(keys.tolist()):
            expert, adapter = divmod(key, adapters)
            routes[expert].append((adapter, src, slot))
    for group in routes:
        group.sort(reverse=True)  # consume the lowest key first with pop()
    sizes = [list(map(len, bank)) for bank in batched(routes, home)]
    loads = list(map(sum, sizes))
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

    dest = [torch.full((len(keys),), -1) for keys in ids]
    replicas = torch.tensor([[e for e, _ in bank[home:]] for bank in banks])
    plans = []
    for dst, bank in enumerate(banks):
        row = 0
        ends = []
        for expert, n in bank:
            chunks: list[list[tuple[int, int]]] = [[] for _ in range(adapters)]
            for _ in range(n):
                adapter, src, slot = routes[expert].pop()
                chunks[adapter].append((src, slot))
            for chunk in chunks:
                shift = dst * (len(chunk) // world)
                for src, slot in chunk[shift:] + chunk[:shift]:
                    dest[src][slot] = (dst << 32) | row
                    row += 1
                ends.append(row)
        ends[-1] = rows
        plans.append(
            Placement(dest[dst], torch.tensor(ends, dtype=torch.int32), replicas, rows)
        )
    return plans


def _group(
    ids: list[Tensor],
    home: int,
    adapters: int,
) -> list[Placement]:
    device = "cuda"
    groups = len(ids) * home * adapters
    hist = torch.stack([torch.bincount(x, minlength=groups) for x in ids]).to(
        device=device, dtype=torch.int32
    )
    rows = max(map(len, ids))
    plans = []
    for rank, routes in enumerate(ids):
        keys, order = routes.to(device).sort(stable=True)
        boundaries = torch.arange(groups + 1, device=device, dtype=keys.dtype)
        starts = torch.searchsorted(keys, boundaries, out_int32=True)
        plans.append(_place(keys, order, starts, hist, rank, rows, adapters))
    return plans


def test_split_experts_and_borrow_after_sending() -> None:
    # Loads [6, 6, 0] and target 4. Rank 0 gives all four requested rows
    # to rank 2, then borrows two rows from rank 1. Both experts split.
    ids = [
        torch.tensor([0, 0, 1, 4, 5, 5, 5]),
        torch.tensor([0, 1, 1, 4, 4]),
        torch.empty(0, dtype=torch.long),
    ]
    plans = _reference(ids, home=2, adapters=2)
    dest = torch.cat([p.dest for p in plans])
    assert len(dest.unique()) == sum(map(len, ids))
    for rank, p in enumerate(plans):
        assert p.replicas.tolist() == [[2, -1], [-1, -1], [0, -1]]
        assert p.ends[-1] == p.rows == 7
        assert (p.ends[:-1] <= 4).all()
        mask = dest >> 32 == rank
        assert mask.sum() == 4
        # Decode every route from the local expert/adapter boundaries.
        keys = torch.searchsorted(p.ends, dest[mask] & 0xFFFFFFFF, right=True)
        bank = torch.cat((torch.arange(2 * rank, 2 * rank + 2), p.replicas[rank]))
        assert torch.equal(bank[keys // 2] * 2 + keys % 2, torch.cat(ids)[mask])


@pytest.mark.gpu
def test_stable_route_keys() -> None:
    device = "cuda"
    # An out-of-range ID must not wrap to a valid key in the narrow sort.
    for groups in (255, 256, 32767, 32768):
        ids = torch.tensor([groups - 1, 0, 2**32, 0, -1, groups, 0], device=device)
        live = torch.tensor(6, device=device)
        keys = _route_keys(ids, groups, 1, None, live)
        values, order = keys.sort(stable=True)
        assert values.tolist() == [0, 0, groups - 1, groups, groups, groups, groups]
        assert order.tolist() == [1, 3, 0, 2, 4, 5, 6]
        boundaries = torch.arange(groups + 1, device=device, dtype=values.dtype)
        assert torch.searchsorted(values, boundaries)[-1].item() == 3

    ids = torch.tensor([[1, 1], [2**63 - 1, 0], [0, 2]], device=device)
    slots = torch.tensor([3, 1, 2], device=device)
    keys = _route_keys(ids, 3, 3, slots, None)
    assert keys.tolist() == [9, 9, 9, 1, 2, 8]


def _prefix_worker(rank: int, store: Path) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=store.as_uri())
    group = dist.group.WORLD
    assert group is not None
    # Split expert 1 across both ranks and three adapter slots.
    ids = torch.tensor([[1, 0], [1, 2]] * 5)
    slots = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2])
    routes = [ids[i : i + 9] * 3 + slots[:, None] for i in range(2)]
    local_ids = ids[rank : rank + 9].cuda()
    # Exercise a strided view into a larger source-token table.
    local_slots = slots.to(local_ids.device).repeat_interleave(2)[::2]
    live = local_ids.new_tensor(local_ids.numel())
    maximum = live.clone()

    def place() -> tuple[Placement, Tensor]:
        plan = place_routes(
            local_ids,
            4,
            group,
            local_ids.numel(),
            3,
            adapter_slots=local_slots,
            live_rows=(live, maximum),
        )
        assert plan.published is not None
        return plan, peer_sources(plan.published, plan.rows, group)

    place()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan, source = place()
    for lengths in [(9, 9), (9, 2), (1, 7), (5, 0), (0, 0), (7, 8), (9, 9)]:
        live.fill_(lengths[rank] * local_ids.size(1))
        maximum.fill_(max(lengths) * local_ids.size(1))
        graph.replay()
        rows = [routes[i][:n].flatten() for i, n in enumerate(lengths)]
        ref = _reference(rows, home=2, adapters=3)
        bound = ref[rank].rows
        assert torch.equal(plan.replicas.cpu(), ref[rank].replicas)
        assert torch.equal(plan.ends.cpu().clamp_max(bound), ref[rank].ends)
        n = len(rows[rank])
        assert torch.equal(plan.dest[:n].cpu(), ref[rank].dest)
        padding = torch.arange(n, local_ids.numel()) + (rank << 32)
        assert torch.equal(plan.dest[n:].cpu(), padding)
        assert plan.published is not None
        padding[: bound - n] = -1
        assert torch.equal(plan.published[n:].cpu(), padding)
        expected = [-1] * bound
        for sender, remote in enumerate(ref):
            for slot, dest in enumerate(remote.dest.tolist()):
                if dest >> 32 == rank:
                    expected[dest & 0xFFFFFFFF] = (sender << 32) | slot
        assert source[:bound].tolist() == expected
    graph.reset()
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True)
def test_live_prefix(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_prefix_worker, (tmp_path / "store",), 2)


@pytest.mark.gpu
def test_device_placement_matches_cpu() -> None:
    gen = torch.Generator().manual_seed(173)
    # Include a non-power-of-two EP group, a split across many adapters
    # and a single expert receiving all routes. The final rank sends none.
    for world, home, adapters in [(3, 5, 19), (8, 48, 1)]:
        for groups in (world * home * adapters, 1):
            ids = [
                torch.randint(groups, (31 * r,), generator=gen, dtype=torch.int32)
                for r in reversed(range(world))
            ]
            cpu = _reference(ids, home, adapters)
            gpu = _group(ids, home, adapters)
            for expected, actual in zip(cpu, gpu, strict=True):
                assert torch.equal(expected.dest, actual.dest.cpu())
                assert torch.equal(expected.ends, actual.ends.cpu())
                assert torch.equal(expected.replicas, actual.replicas.cpu())
