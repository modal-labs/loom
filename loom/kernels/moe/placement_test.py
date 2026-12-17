"""Check expert placement and live-route agreement across EP ranks."""

from __future__ import annotations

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
    row_bound,
)


def _group(
    ids: list[Tensor],
    home: int,
    adapters: int,
    alignment: int,
    device: str,
    *,
    owner_gradients: bool = False,
) -> list[Placement]:
    groups = len(ids) * home * adapters
    hist = torch.stack([torch.bincount(x, minlength=groups) for x in ids]).to(
        device=device, dtype=torch.int32
    )
    rows = row_bound(max(map(len, ids)), home, alignment)
    plans = []
    for rank, routes in enumerate(ids):
        keys, order = routes.to(device).sort(stable=True)
        boundaries = torch.arange(groups + 1, device=device, dtype=keys.dtype)
        starts = torch.searchsorted(keys, boundaries, out_int32=True)
        plans.append(
            _place(
                keys,
                order,
                starts,
                hist,
                rank,
                rows,
                adapters,
                alignment,
                owner_gradients=owner_gradients,
            )
        )
    return plans


def test_owner_routes_follow_source_order_across_splits() -> None:
    # Three ranks, two home experts each, three documents. The busiest
    # expert is split across all three ranks, even inside a document.
    ids = [
        torch.tensor([1, 0, 2, 1, 0, 9, 1]),
        torch.tensor([1, 1, 5, 1, 1]),
        torch.tensor([1, 1, 1, 0, 1]),
    ]
    plans = _group(ids, 2, 3, 8, "cpu", owner_gradients=True)
    dest = torch.cat([p.dest for p in plans])
    for rank, plan in enumerate(plans):
        owner = plan.owner
        assert owner is not None
        for e in range(2):
            start = 0
            for doc, end in enumerate(owner.ends[e].tolist()):
                logical = torch.arange(start, end)
                executor = torch.searchsorted(owner.prefix[e], logical, right=True)
                row = logical + owner.base[e, executor]
                mask = torch.cat(ids) == (rank * 2 + e) * 3 + doc
                assert torch.equal((executor << 32) | row, dest[mask])
                start = end


def test_split_experts_and_borrow_after_sending() -> None:
    # Loads [6, 6, 0] and target 4. Rank 0 gives all four requested rows
    # to rank 2, then borrows two rows from rank 1. Both experts split.
    ids = [
        torch.tensor([0, 0, 1, 4, 5, 5, 5]),
        torch.tensor([0, 1, 1, 4, 4]),
        torch.empty(0, dtype=torch.long),
    ]
    plans = _group(ids, home=2, adapters=2, alignment=8, device="cpu")
    dest = torch.cat([p.dest for p in plans])
    assert len(dest.unique()) == sum(map(len, ids))
    for rank, p in enumerate(plans):
        assert p.replicas.tolist() == [[2, -1], [-1, -1], [0, -1]]
        assert (p.ends[1::2] % 8 == 0).all() and p.ends[-1] == p.rows
        mask = dest >> 32 == rank
        assert mask.sum() == 4
        # Decode every route from the padded local expert/adapter boundaries.
        keys = torch.searchsorted(p.ends, dest[mask] & 0xFFFFFFFF, right=True)
        bank = torch.cat((torch.arange(2 * rank, 2 * rank + 2), p.replicas[rank]))
        assert torch.equal(bank[keys // 2] * 2 + keys % 2, torch.cat(ids)[mask])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_stable_route_keys(device: str) -> None:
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


def _prefix_worker(rank: int, store: Path, cuda: bool) -> None:
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if cuda else "gloo", rank=rank, world_size=2, init_method=store.as_uri()
    )
    group = dist.group.WORLD
    assert group is not None
    # Split expert 1 across both ranks and three adapter slots.
    ids = torch.tensor([[1, 0], [1, 2]] * 5)
    slots = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2])
    routes = [ids[i : i + 9] * 3 + slots[:, None] for i in range(2)]
    local_ids = ids[rank : rank + 9].to("cuda" if cuda else "cpu")
    # Exercise a strided view into a larger source-token table.
    local_slots = slots.to(local_ids.device).repeat_interleave(2)[::2]
    live = local_ids.new_tensor(len(local_ids))
    maximum = live.clone()

    def place() -> tuple[Placement, Tensor | None]:
        plan = place_routes(
            local_ids,
            4,
            group,
            local_ids.numel(),
            3,
            adapter_slots=local_slots,
            live_tokens=live,
            max_tokens=maximum,
        )
        assert plan.published is not None
        return plan, peer_sources(plan.published, plan.rows, group) if cuda else None

    if cuda:
        place()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan, source = place()

    for lengths in [(9, 9), (9, 2), (1, 7), (5, 0), (0, 0), (7, 8), (9, 9)]:
        live.fill_(lengths[rank])
        maximum.fill_(max(lengths))
        if cuda:
            graph.replay()
        else:
            plan, source = place()
        rows = [routes[i][:n].flatten() for i, n in enumerate(lengths)]
        ref = _group(rows, home=2, adapters=3, alignment=1, device="cpu")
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
        if source is not None:
            expected = [-1] * bound
            for sender, remote in enumerate(ref):
                for slot, dest in enumerate(remote.dest.tolist()):
                    if dest >> 32 == rank:
                        expected[dest & 0xFFFFFFFF] = (sender << 32) | slot
            assert source[:bound].tolist() == expected
    if cuda:
        graph.reset()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "cuda", [False, pytest.param(True, marks=pytest.mark.gpu(count=2, dedicated=True))]
)
def test_live_prefix(tmp_path: Path, cuda: bool) -> None:
    torch.multiprocessing.spawn(_prefix_worker, (tmp_path / "store", cuda), 2)


@pytest.mark.gpu
def test_device_placement_matches_cpu() -> None:
    gen = torch.Generator().manual_seed(173)
    # Include a non-power-of-two EP group, a split across many adapters
    # and a single expert receiving all routes. The final rank sends none.
    for world, home, adapters, alignment in [(3, 5, 19, 16), (8, 48, 1, 1)]:
        for groups in (world * home * adapters, 1):
            ids = [
                torch.randint(groups, (31 * r,), generator=gen, dtype=torch.int32)
                for r in reversed(range(world))
            ]
            cpu = _group(ids, home, adapters, alignment, "cpu")
            gpu = _group(ids, home, adapters, alignment, "cuda")
            for expected, actual in zip(cpu, gpu, strict=True):
                assert torch.equal(expected.dest, actual.dest.cpu())
                assert torch.equal(expected.ends, actual.ends.cpu())
                assert torch.equal(expected.replicas, actual.replicas.cpu())


def _owner_worker(rank: int, store: Path) -> None:
    from .owner_gradients import OwnerGradients
    from .replicas import ReplicaPool

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=store.as_uri(), device_id=device
    )
    group = dist.group.WORLD
    assert group is not None
    pool = ReplicaPool(group)
    tokens, topk, docs = 257, 2, 3
    # Exercise down B with two experts contributing to the same partial.
    home, width = 17, 4096
    rows = tokens * topk
    ids = torch.zeros(tokens, topk, device=device, dtype=torch.long)
    slots = torch.zeros(tokens, device=device, dtype=torch.long)
    live = ids.new_zeros(())
    maximum = live.clone()
    route_keys = ids.new_zeros(rows, 2)
    routed_keys = torch.empty_like(route_keys)

    torch.manual_seed(314)
    grad = torch.randn(2 * rows, width, dtype=torch.bfloat16, device=device)
    x = torch.randn(2 * rows, 16, dtype=torch.bfloat16, device=device)

    def schedule(a: int, b: int) -> None:
        # Expert 0 alternates between several split points across owners.
        # The target routes are the same. Keep an empty document slot too.
        n = (a, b)[rank]
        length = 97 + rank
        live.fill_(n + length)
        maximum.fill_(max(a + 97, b + 98))
        ids[:n] = ids.new_tensor([home, 2 * home - 1])
        ids[n:] = ids.new_tensor([0, home - 1])
        slots[:n].zero_()
        slots[n:].fill_(1)
        route_keys.zero_()
        route_keys[: (n + length) * topk, 0] = rank + 1
        route_keys[: (n + length) * topk, 1] = torch.arange(
            -n * topk, length * topk, device=device
        )

    def evaluate() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        placement = place_routes(
            ids,
            2 * home,
            group,
            rows,
            docs,
            adapter_slots=slots,
            live_tokens=live,
            max_tokens=maximum,
            owner_gradients=True,
        )
        assert placement.published is not None
        source = peer_sources(
            placement.published,
            rows,
            group,
            route_keys=route_keys,
            routed_keys=routed_keys,
        )
        owner = OwnerGradients.prepare(
            placement, pool, max_rows=rows, max_width=width + 16
        )
        ordinal = ((routed_keys[:, 0] - 1) * rows + routed_keys[:, 1]).remainder(
            2 * rows
        )
        g, y = grad[ordinal], x[ordinal]
        return (
            source,
            owner.project(g, y),
            owner.project(y, g),
            owner.project(g, y, shared=True),
            placement.replicas,
        )

    schedule(39, 0)
    evaluate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        source, dw, transpose, shared, replicas = evaluate()

    expected = None
    placements = set()
    for a, b in ((39, 0), (0, 0), (120, 140), (25, 154), (39, 0)):
        schedule(a, b)
        graph.replay()
        placements.add(tuple(replicas.flatten().tolist()))
        keys = route_keys.new_zeros(rows, 2)
        for i, length in enumerate((a, b)):
            match = (source >> 32 == i) & (
                (source & 0xFFFFFFFF) < (97 + i + length) * topk
            )
            keys[match, 0] = i + 1
            keys[match, 1] = (source[match] & 0xFFFFFFFF) - length * topk
        assert torch.equal(routed_keys, keys)
        per_expert = dw.view(home, docs, width, 16)
        target = per_expert[:, 1]
        if expected is None:
            expected = target.clone()
        assert torch.equal(expected, target)
        assert not dw[2::docs].count_nonzero()
        assert torch.equal(transpose, dw.mT)
        assert torch.equal(
            shared.view(-1, docs, width, 16).sum(0), per_expert.float().sum(0)
        )
        for e in range(2):
            counts = (97, 98) if rank == 0 else (a, b)
            k = torch.cat(
                [
                    torch.arange(count, device=device) * topk
                    + e
                    + i * rows
                    - (count * topk if rank else 0)
                    for i, count in enumerate(counts)
                ]
            ).remainder(2 * rows)
            ref = grad[k].float().T @ x[k].float()
            torch.testing.assert_close(
                per_expert[e * (home - 1), 1 - rank],
                ref.bfloat16(),
                atol=0.02,
                rtol=0.01,
            )
    assert len(placements) > 1
    graph.reset()
    pool.close()
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_owner_gradients_and_route_keys(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_owner_worker, (tmp_path / "store",), 2)
