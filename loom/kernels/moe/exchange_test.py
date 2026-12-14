"""Exercise >2 peers, including a rank with no source tokens."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist

from loom._testing import run_cpu_workers


def _worker(rank: int, store: str) -> None:
    from .exchange import make_exchange, replicas

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=3
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        torch.manual_seed(900)
        counts = (0, 2, 7)
        # The source rank with 7 tokens sends all 14 of its routes to rank 0.
        slots = torch.cat((torch.tensor([15, 29, 16, 32]), torch.randperm(14)))
        tag = ((slots // 14) << 32) + slots % 14
        plan = make_exchange(tag.split([2 * n for n in counts])[rank], 14, group)
        data = torch.arange(9 * 5, dtype=torch.float32).view(9, 5)
        x = data.split(counts)[rank].clone().requires_grad_()
        routed = plan.dispatch_tokens(x, 2)
        expected = torch.zeros(42, 5)
        expected[slots] = data.repeat_interleave(2, 0)
        assert torch.equal(routed, expected.chunk(3)[rank])
        scores = torch.tensor([0.25, 0.75]).repeat(len(x), 1).requires_grad_()
        combined = plan.combine_weighted(routed, scores)
        dx, ds = torch.autograd.grad(combined.sum(), (x, scores))
        assert torch.equal(combined, x)
        assert torch.equal(dx, torch.ones_like(x))
        assert torch.equal(ds, x.sum(1, keepdim=True).expand_as(ds))

        # Both other ranks borrow rank 0's first expert. The second guest
        # slot is empty. Neither the expert count nor width divides by EP.
        ids = torch.tensor([[-1, -1], [0, -1], [0, -1]])
        home = (
            torch.arange(10, dtype=torch.float32)
            .view(2, 5)
            .add(10 * rank)
            .requires_grad_()
        )
        bank = replicas(home, ids, group)
        assert torch.equal(bank[2], torch.arange(5) if rank else torch.zeros(5))
        assert torch.equal(bank[3], torch.zeros(5))
        (grad,) = torch.autograd.grad(bank.sum(), home)
        expected_grad = torch.ones_like(home)
        if rank == 0:
            expected_grad[0] = 3
        assert torch.equal(grad, expected_grad)
    finally:
        dist.destroy_process_group()


def test_ragged_three_rank_exchange(tmp_path: Path) -> None:
    run_cpu_workers(_worker, str(tmp_path / "store"), nprocs=3)
