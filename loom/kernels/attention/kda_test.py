"""A direct context handoff keeps KDA on the causal prefill schedule."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from .kda import KDAState
from .recurrent import delta_rule


def _compare(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        group = dist.group.WORLD
        assert group is not None
        torch.manual_seed(391)
        heads = 8
        decay = torch.zeros(heads, device="cuda")
        bias = torch.full((heads * 128,), -8.0, device="cuda")
        for length in (40, 256, 1000, 20000):

            def rows(*shape: int) -> Tensor:
                return torch.randn(
                    1, length, *shape, device="cuda", dtype=torch.bfloat16
                )

            full = (
                rows(heads, 128),
                rows(heads, 128),
                rows(heads, 128),
                rows(heads, 128),
                rows(heads).float(),
            )
            dy = rows(heads, 128)
            for x in (*full, dy):
                dist.broadcast(x, 0)
            for x in full:
                x.requires_grad_()
            scan = partial(delta_rule, log_decay=decay, dt_bias=bias, lower_bound=-5.0)
            expected = scan(*full)
            ref = torch.autograd.grad(expected, full, dy)

            # A short last chunk is also a valid prefix of the longer prefill.
            n = length - 13
            prefix = scan(*(x[:, :n] for x in full))
            torch.testing.assert_close(prefix, expected[:, :n], rtol=0, atol=0)

            width = length // 2
            part = slice(rank * width, (rank + 1) * width)
            local = tuple(x[:, part].detach().requires_grad_() for x in full)
            state = KDAState()
            local_scan = partial(scan, *local, group=group, state=state)
            out = local_scan()
            torch.testing.assert_close(out, expected[:, part], rtol=0, atol=0)
            assert state.initial is not None and state.initial.dtype == torch.float32
            replay = local_scan()
            torch.testing.assert_close(replay, out, rtol=0, atol=0)
            grads = torch.autograd.grad(replay, local, dy[:, part])
            repeated = torch.autograd.grad(out, local, dy[:, part])
            for grad, again, target in zip(grads, repeated, ref, strict=True):
                assert torch.equal(
                    grad.contiguous().view(torch.uint8),
                    again.contiguous().view(torch.uint8),
                )
                grad_ref = target[:, part].float()
                assert (grad.float() - grad_ref).norm() <= 0.03 * grad_ref.norm()

            # A short neighbor leaves a zero-width shard after alignment.
            # The long document can trigger automatic splits in cuDNN.
            packed = tuple(torch.cat((x[:, :18], x, x[:, -14:]), 1) for x in local)
            combined = scan(*packed, group=group, widths=(18, width, 14))
            middle = combined[:, 18 : 18 + width]
            torch.testing.assert_close(middle, out, rtol=0, atol=0)
            packed_grads = torch.autograd.grad(middle, packed, dy[:, part])
            for grad, target in zip(packed_grads, grads, strict=True):
                diff = grad[:, 18 : 18 + width].float() - target.float()
                assert diff.norm() <= 0.03 * target.float().norm()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_direct_kda_handoff(tmp_path: Path) -> None:
    mp.spawn(_compare, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
