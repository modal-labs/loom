"""Check expert placement and live-route agreement across EP ranks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom._testing import run_cpu_workers

from .placement import Placement, _place, place_routes, row_bound


def _group(
    ids: list[Tensor],
    home: int,
    adapters: int,
    alignment: int,
    device: str,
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
        plans.append(_place(keys, order, starts, hist, rank, rows, adapters, alignment))
    return plans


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


def _check_prefix(
    group: dist.ProcessGroup, keys: Tensor, adapters: int, *, unequal: bool = False
) -> None:
    from .nvlink import peer_routes, prepare_peer_plan

    live = torch.tensor(len(keys), device=keys.device)
    maximum = live.clone() if unequal else None
    peer = None

    def place() -> tuple[Placement, Tensor | None]:
        plan = place_routes(
            keys, 4, group, keys.numel(), adapters, live_tokens=live, max_tokens=maximum
        )
        source = peer_routes(plan, peer, keys)[0] if peer is not None else None
        return plan, source

    graph = None
    if keys.is_cuda:
        peer = prepare_peer_plan(
            group,
            keys.device,
            max_rows=keys.numel(),
            max_width=32,
            max_slots=keys.numel(),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            place()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                plan, source = place()
        stream.synchronize()

    sizes = [(9, 9), (2, 2), (0, 0), (7, 7), (9, 9)]
    if unequal:
        # Move the largest prefix between peers, including an empty sender.
        sizes = [(9, 2), (1, 7), (5, 0), (0, 0), (7, 8), (9, 9)]
    for lengths in sizes:
        n = lengths[group.rank()]
        live.fill_(n)
        if maximum is not None:
            maximum.fill_(max(lengths))
        if graph is None:
            plan, source = place()
        else:
            graph.replay()
        rows = n * keys.size(1)
        bound = max(lengths) * keys.size(1)
        ref = place_routes(keys[:n], 4, group, bound, adapters)
        assert torch.equal(plan.replicas, ref.replicas)
        assert torch.equal(plan.ends.clamp_max(bound), ref.ends)
        assert torch.equal(plan.ends[:-1], ref.ends[:-1])
        assert plan.ends[-1] == plan.rows == keys.numel()
        assert torch.equal(plan.dest[:rows], ref.dest)
        local = torch.arange(keys.numel(), device=keys.device) + (group.rank() << 32)
        assert torch.equal(plan.dest[rows:], local[rows:])
        if unequal:
            assert plan.published is not None
            published = plan.dest.clone()
            published[rows:bound] = -1
            assert torch.equal(plan.published, published)
        else:
            assert plan.published is None
        if peer is not None:
            assert source is not None
            # Check both executions against an independent inverse. Comparing
            # only to eager would miss the same dropped peer in both paths.
            eager, _ = peer_routes(ref, peer, keys[:n])
            sent = plan.dest.new_empty(group.size(), keys.numel())
            dist.all_gather_single(sent.flatten(), plan.dest, group=group)
            expected = [-1] * bound
            for sender, destinations in enumerate(sent.tolist()):
                for slot, dest in enumerate(
                    destinations[: lengths[sender] * keys.size(1)]
                ):
                    if dest >> 32 == group.rank():
                        expected[dest & 0xFFFFFFFF] = (sender << 32) | slot
            assert eager.tolist() == expected
            assert source[:bound].tolist() == expected
            assert torch.equal(source[bound:], local[bound:])
    if graph is not None:
        graph.reset()
    else:
        live.fill_(group.rank() + 2)
        with pytest.raises(
            RuntimeError,
            match="incorrect maximum" if unequal else "unequal live prefixes",
        ):
            place()


def _prefix_worker(rank: int, store: Path, cuda: bool = False) -> None:
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        rank=rank,
        world_size=2,
        init_method=store.as_uri(),
        device_id=device if cuda else None,
    )
    group = dist.group.WORLD
    assert group is not None
    # Both ranks favor expert zero, forcing some work to move to rank 1.
    ids = torch.tensor([[0, rank + 1]] * 9, dtype=torch.int32, device=device)
    _check_prefix(group, ids, 1)
    # Expert 1 splits across executors and adapters. Its last adapter has
    # real rows in the final guest group, adjacent to the padded tail.
    ids = torch.tensor([[1, 0], [1, 2]] * 5, device=device)[rank : rank + 9]
    slots = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2], device=device)
    mixed = ids * 3 + slots[:, None]
    _check_prefix(group, mixed, 3)
    _check_prefix(group, mixed, 3, unequal=True)
    dist.destroy_process_group()


def test_live_prefix_preserves_remote_routes_and_assigns_padding_locally(
    tmp_path: Path,
) -> None:
    run_cpu_workers(_prefix_worker, tmp_path / "store")


@pytest.mark.gpu(count=2, dedicated=True)
def test_live_prefix_cuda_graph(peer_store: str) -> None:
    torch.multiprocessing.spawn(_prefix_worker, args=(Path(peer_store), True), nprocs=2)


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
