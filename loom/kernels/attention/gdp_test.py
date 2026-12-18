"""Check context-parallel gated delta products against the serial FLA scan."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.engine import _deterministic_training

from .recurrent import delta_rule


def _assert_bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.dtype == expected.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
    )


@_deterministic_training()
def _compare(
    groups: tuple[dist.ProcessGroup, ...], docs: tuple[int, ...], *, final_loss: bool
) -> None:
    torch.manual_seed(542)
    heads, updates = 4, 3

    def rows(*shape: int) -> Tensor:
        return torch.randn(1, sum(docs), *shape, dtype=torch.bfloat16).cuda()

    full = (
        rows(heads, 128),
        rows(heads * updates, 128),
        rows(heads * updates, 64),
        rows(heads),
        rows(heads * updates) - 2,
    )
    for x in full:
        x.requires_grad_()
    # Slow decay and weak updates preserve a signal across several ranks.
    scan = partial(
        delta_rule,
        log_decay=torch.linspace(-8, -5, heads, device="cuda"),
        dt_bias=torch.zeros(heads, dtype=torch.bfloat16, device="cuda"),
        num_householder=updates,
    )
    dy = rows(heads, 64)
    if final_loss:
        # Earlier ranks must receive the entire signal through their final states.
        for doc in dy.split(docs, dim=1):
            doc[:, :-16].zero_()
    expected = scan(*full, widths=docs)
    gradients = torch.autograd.grad(expected, full, dy)

    for group in groups:
        widths = tuple(n // group.size() for n in docs)
        indices = torch.arange(sum(docs), device="cuda").split(docs)
        part = torch.cat([doc.chunk(group.size())[group.rank()] for doc in indices])
        local = tuple(x[:, part].detach().requires_grad_() for x in full)
        run = partial(scan, *local, group=group, widths=widths)
        out = run()
        actual = torch.autograd.grad(out, local, dy[:, part])
        replay = run()
        repeated = torch.autograd.grad(replay, local, dy[:, part])
        _assert_bits(out, expected[:, part])
        _assert_bits(replay, out)
        for name, grad, again, ref in zip(
            ("q", "k", "v", "decay", "beta"), actual, repeated, gradients, strict=True
        ):
            _assert_bits(grad, again)
            want = ref[:, part].float()
            error = (grad.float() - want).norm()
            assert error <= 0.02 * want.norm(), (
                f"CP{group.size()} rank {group.rank()} {name} error {error}, "
                f"reference norm {want.norm()}"
            )


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4, init_method=rendezvous)
    try:
        pair, _ = dist.new_subgroups(group_size=2)
        world = dist.group.WORLD
        assert world is not None and pair is not None
        _compare((pair, world), (256, 512), final_loss=True)
        # Moving cuts to 64-token boundaries leaves empty shards for the first doc.
        _compare((pair, world), (8, 264, 1024), final_loss=False)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=4, dedicated=True, sm=(100, 103))
def test_gdp_state_handoff(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=4)
