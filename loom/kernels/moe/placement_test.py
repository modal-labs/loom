"""Exercise complete EP groups without launching separate processes."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from .placement import Placement, _place, row_bound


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
