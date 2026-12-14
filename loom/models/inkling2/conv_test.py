from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention.cp_exchange import add_left_halo_grad, left_halo
from loom.parallelism import ContiguousShard

from .attention import ShortConv, _convolve, _DynamicConv


def _check_halo(rank: int, init: str, world: int) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world,
        init_method=init,
        timeout=timedelta(seconds=20),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        # Ragged shards, then a halo spanning several ranks and a document reset.
        for docs in ((7, 14, 26), (3, 6)):
            packed = PackedDocuments.from_lengths(docs, "cpu")
            widths = tuple(
                t.numel() for t in packed.position_ids.tensor_split(world, dim=1)
            )
            start = sum(widths[:rank])
            cols = slice(start, start + widths[rank])
            pos = packed.position_ids[:, cols]
            cp = ContiguousShard(group, pos, packed, start, sum(docs), widths)
            # The fused backward adds only the trailing rows, even when
            # several neighbors contribute to one short shard.
            rows = torch.randn(2, widths[rank], 2, 4, requires_grad=True)
            halo = left_halo(rows, 3, cp)
            assert halo is not None
            dh = torch.randn_like(halo)
            (expected,) = torch.autograd.grad(halo, rows, dh)
            dx = torch.zeros_like(rows)
            add_left_halo_grad(dx, dh, cp)
            torch.testing.assert_close(dx, expected)
            torch.manual_seed(42)
            for conv in (ShortConv(8, 4), _DynamicConv(6, 2, 4, 4)):
                x = torch.randn(1, sum(docs), 8, requires_grad=True)
                extra = ()
                if isinstance(conv, _DynamicConv):
                    extra = (torch.randn(1, sum(docs), 6, requires_grad=True),)
                out = conv(x, packed.position_ids, *extra)
                dy = torch.randn_like(out)
                ref = torch.autograd.grad(out, (x, *extra), dy)
                local = tuple(t[:, cols].detach().requires_grad_() for t in (x, *extra))
                actual = checkpoint(
                    conv, local[0], pos, *local[1:], cp, use_reentrant=False
                )
                torch.testing.assert_close(actual, out[:, cols])
                grads = torch.autograd.grad(actual, local, dy[:, cols])
                for grad, expected in zip(grads, ref, strict=True):
                    torch.testing.assert_close(grad, expected[:, cols])
    finally:
        dist.destroy_process_group()


def test_packed_conv_context_parallel(tmp_path: Path) -> None:
    run_cpu_workers(_check_halo, f"file://{tmp_path / 'store'}", 4, nprocs=4)


@pytest.mark.gpu(sm_min=90)
def test_fused_short_conv() -> None:
    torch.manual_seed(78)
    positions = PackedDocuments.from_lengths((6, 3, 14), "cuda").position_ids
    x = torch.randn(1, 23, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    source = torch.randn_like(x, requires_grad=True)
    dy = torch.randn_like(x)
    for conv in (ShortConv(256, 4), _DynamicConv(256, 2, 128, 4)):
        conv.cuda().bfloat16().requires_grad_(False)
        if isinstance(conv, _DynamicConv):
            args = (source,)
            taps = conv.static_w
            dynamic = torch.nn.functional.linear(source, conv.weight_proj).view(
                1, 23, 2, 4
            )
        else:
            args = ()
            taps = conv.weight[:, 0].T.flip(0)
            dynamic = None
        expected = _convolve(x, positions, taps, dynamic, None)
        actual = conv(x, positions, *args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gradients = torch.autograd.grad(actual, (x, *args), dy)
        reference = torch.autograd.grad(expected, (x, *args), dy)
        for grad, ref in zip(gradients, reference, strict=True):
            assert (grad.float() - ref.float()).norm() < 1e-3 * ref.float().norm()
