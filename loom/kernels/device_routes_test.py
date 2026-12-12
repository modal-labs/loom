"""Exercise rotated sender order and padded expert spans on a single GPU."""

from __future__ import annotations

import pytest
import torch
import triton

from loom.kernels.nvlink_moe import _route_offsets, _route_slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA route planner")
@pytest.mark.parametrize(
    ("world", "experts", "align", "slots"),
    [(1, 1, 1, 0), (3, 5, 1, 37), (16, 24, 128, 277), (33, 129, 8, 13)],
)
def test_route_maps(world: int, experts: int, align: int, slots: int) -> None:
    rng = torch.Generator().manual_seed(1709)
    ids = torch.randint(world * experts, (world, slots), generator=rng)
    counts = torch.stack(
        [torch.bincount(row, minlength=world * experts) for row in ids]
    )
    spans = ((counts.sum(0).view(world, experts) + align - 1) // align) * align
    capacity = int(spans.sum(1).max()) + align
    receiver = torch.full((world, capacity), -1, dtype=torch.int64, device="cuda")
    pointers = torch.tensor([row.data_ptr() for row in receiver], device="cuda")
    expected = torch.full_like(receiver, -1, device="cpu")
    remote_dests = torch.empty_like(ids)
    # Direct CPU reference: visit each receiver's senders in cyclic order,
    # preserving their original top-k slot order within each expert.
    next_row = (spans.cumsum(1) - spans).flatten()
    for shift in range(world):
        for owner in range(world):
            rank = (owner + shift) % world
            for slot, key in enumerate(ids[rank].tolist()):
                if key // experts == owner:
                    row = next_row[key].item()
                    expected[owner, row] = (rank << 32) + slot
                    remote_dests[rank, slot] = (owner << 32) + row
                    next_row[key] += 1

    counts = counts.cuda()
    peers = torch.arange(world, device="cuda")
    for rank, row_ids in enumerate(ids):
        keys, order = row_ids.to(dtype=torch.int32, device="cuda").sort(stable=True)
        starts = torch.searchsorted(
            keys, torch.arange(world * experts + 1, device="cuda")
        )
        before = (peers - peers[:, None]) % world < (rank - peers[:, None]) % world
        base = torch.empty_like(counts[rank])
        ends = base.new_empty(experts, dtype=torch.int32)
        fits = base.new_empty(world, dtype=torch.bool)
        _route_offsets[(world,)](
            counts,
            starts,
            before,
            base,
            ends,
            fits,
            world,
            experts,
            rank,
            capacity,
            align,
            slots,
            min(32, triton.next_power_of_2(world)),
            min(128, triton.next_power_of_2(experts)),
        )
        assert fits.all().item()
        expected_ends = spans[rank].cumsum(0).int()
        expected_ends[-1] = capacity
        assert torch.equal(ends.cpu(), expected_ends)
        if slots:
            dest = torch.empty_like(order)
            _route_slots[(triton.cdiv(slots, 256),)](
                keys,
                order,
                base,
                dest,
                pointers,
                rank,
                slots,
                experts,
                world,
                capacity,
                256,
            )
            assert torch.equal(dest.cpu(), remote_dests[rank])
    assert torch.equal(receiver.cpu(), expected)
