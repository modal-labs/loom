from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention.cp_exchange import HaloExchange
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
            exchange = HaloExchange(cp, 3)
            halo = exchange.fetch(rows)
            assert halo is not None
            dh = torch.randn_like(halo)
            (expected,) = torch.autograd.grad(halo, rows, dh)
            dx = torch.zeros_like(rows)
            exchange.add_grad(dx, dh)
            torch.testing.assert_close(dx, expected)
            # Joint K/V exchange and a single latent share the same adjoint.
            window = torch.cat(exchange.window_kv(*rows.split((1, 3), -1)), -1)
            latent = exchange.prepend(rows)
            dy = torch.cat((dh, torch.ones_like(rows)), dim=1)
            for output in (window, latent):
                torch.testing.assert_close(output, torch.cat((halo, rows), dim=1))
                (actual,) = torch.autograd.grad(output, rows, dy)
                torch.testing.assert_close(actual, expected + 1)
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
@torch.no_grad()
def test_decode_tap_order() -> None:
    # These values distinguish both tap orders and adding the residual
    # early. FP32 loses the first small term between the two large taps.
    x = torch.tensor([2**25, 2, -(2**25), 1], dtype=torch.bfloat16, device="cuda")
    rows = x.view(1, 4, 1).expand(1, 4, 128)
    pos = torch.arange(4, device="cuda")[None]
    static = ShortConv(128, 4).cuda().bfloat16().requires_grad_(False)
    static.weight.fill_(1)
    dynamic = _DynamicConv(128, 1, 128, 4).cuda().bfloat16().requires_grad_(False)
    dynamic.static_w.fill_(1)
    dynamic.weight_proj.zero_()
    for result, expected in (
        (static(rows, pos), 2 * 5**-0.5),
        (dynamic(rows, pos, rows), 1.0),
    ):
        last = result[:, -1]
        torch.testing.assert_close(
            last, torch.full_like(last, expected), rtol=0, atol=0
        )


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
