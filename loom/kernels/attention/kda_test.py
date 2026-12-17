"""A direct context handoff keeps KDA on the causal prefill schedule."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.layers.gated_delta import _context

from .kda import KDAState, kimi_delta_rule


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
            expected = kimi_delta_rule(
                *full, decay, bias, -5.0, None, None, None, batch_invariant=True
            )
            ref = torch.autograd.grad(expected, full, dy)

            # A short last chunk is also a valid prefix of the longer prefill.
            n = length - 13
            prefix = kimi_delta_rule(
                *(x[:, :n] for x in full),
                log_decay=decay,
                dt_bias=bias,
                lower_bound=-5.0,
                cu=None,
                cpu=None,
                context=None,
                batch_invariant=True,
            )
            torch.testing.assert_close(prefix, expected[:, :n], rtol=0, atol=0)

            width = length // 2
            part = slice(rank * width, (rank + 1) * width)
            local = tuple(x[:, part].detach().requires_grad_() for x in full)
            cp = _context(
                (length,), (width, width), group, torch.cuda.current_stream(), False
            )
            state = KDAState()

            def local_scan() -> Tensor:
                return kimi_delta_rule(
                    *local,
                    log_decay=decay,
                    dt_bias=bias,
                    lower_bound=-5.0,
                    cu=cp.cu_seqlens,
                    cpu=cp.cu_seqlens_cpu,
                    context=cp,
                    state=state,
                    batch_invariant=True,
                )

            out = local_scan()
            torch.testing.assert_close(out, expected[:, part], rtol=0, atol=0)
            assert state.initial is not None and state.initial.dtype == torch.float32
            replay = local_scan()
            torch.testing.assert_close(replay, out, rtol=0, atol=0)
            grads = torch.autograd.grad(replay, local, dy[:, part])
            for grad, target in zip(grads, ref, strict=True):
                grad_ref = target[:, part].float()
                assert (grad.float() - grad_ref).norm() <= 0.03 * grad_ref.norm()

            # A short neighbor leaves a zero-width shard after alignment.
            # A long neighbor crosses the 8192-token cuDNN call boundary.
            widths = (18, width, 14)
            packed = tuple(
                torch.cat((x[:, :18], x, x[:, -14:]), 1).detach().requires_grad_()
                for x in local
            )
            combined = kimi_delta_rule(
                *packed,
                log_decay=decay,
                dt_bias=bias,
                lower_bound=-5.0,
                cu=None,
                cpu=None,
                context=cp,
                widths=widths,
                batch_invariant=True,
            )
            torch.testing.assert_close(
                combined[:, 18 : 18 + width], out, rtol=0, atol=0
            )
            packed_dy = torch.cat((dy[:, :18], dy[:, part], dy[:, -14:]), 1)
            packed_grads = torch.autograd.grad(combined, packed, packed_dy)
            for actual, target in zip(packed_grads, grads, strict=True):
                torch.testing.assert_close(
                    actual[:, 18 : 18 + width], target, rtol=0, atol=0
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_direct_kda_handoff(tmp_path: Path) -> None:
    mp.spawn(_compare, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
