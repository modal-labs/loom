"""Check packed and context-parallel gated delta products against a serial scan."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.engine import _deterministic_training

from ..cp.exchange import HaloExchange
from .scan import delta_rule


def _assert_bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.dtype == expected.dtype in (torch.bfloat16, torch.float16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("heads, trainable", [(2, True), (24, False)])
@_deterministic_training()
def test_gdp_conv_layout(heads: int, trainable: bool) -> None:
    from ..qkv_conv import qkv_conv

    torch.manual_seed(651)
    updates, taps = 3, 4
    widths = (heads * 128, heads * updates * 128, heads * updates * 64)
    docs = (1, 22, 65)
    x = torch.randn(1, sum(docs), sum(widths), device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    weight = x.new_empty(sum(widths), taps).normal_().requires_grad_(trainable)
    conv = partial(
        qkv_conv, x, weight, widths, HaloExchange(None, taps - 1), docs, silu=False
    )
    q, k, v = conv()

    def transpose(t: Tensor) -> Tensor:
        return t.unflatten(-1, (heads, updates, -1)).transpose(2, 3).flatten(2)

    expected = q, transpose(k), transpose(v)
    actual = conv(gdp_heads=heads)
    if not trainable:
        assert getattr(actual[0].grad_fn, "saved_tensors")[0] is None
    for got, want in zip(actual, expected, strict=True):
        _assert_bits(got, want)
    dy = tuple(torch.randn_like(y) for y in expected)
    inputs = (x, weight) if trainable else (x,)
    grads = torch.autograd.grad(actual, inputs, dy)
    reference = torch.autograd.grad(expected, inputs, dy)
    for got, want in zip(grads, reference, strict=True):
        _assert_bits(got, want)


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
def test_gdp_packed_prefix() -> None:
    torch.manual_seed(271)
    heads, updates = 4, 3
    docs = (7, 8257, 31)

    def rows(*shape: int) -> Tensor:
        return torch.randn(
            1, sum(docs), *shape, dtype=torch.bfloat16, device="cuda"
        ).requires_grad_()

    inputs = (
        rows(heads, 128),
        rows(heads * updates, 128),
        rows(heads * updates, 64),
        rows(heads),
        rows(heads * updates),
    )
    scan = partial(
        delta_rule,
        log_decay=torch.linspace(-8, -1, heads, device="cuda"),
        dt_bias=torch.zeros(heads, device="cuda"),
        num_householder=updates,
    )
    packed = scan(*inputs, widths=docs, recompute_gdp=True)
    with torch.inference_mode():
        # Token 22 straddles the first 64-update WY boundary. Long prefixes
        # can trigger automatic sequence splitting in cuDNN.
        for length in (1, 21, 22, 64, 65, 8192, 8193, docs[1]):
            part = slice(docs[0], docs[0] + length)
            _assert_bits(scan(*(x[:, part] for x in inputs)), packed[:, part])


@_deterministic_training()
def _compare(
    groups: tuple[dist.ProcessGroup, ...],
    docs: tuple[int, ...],
    *,
    final_loss: bool,
    shape: tuple[int, int, int] = (128, 64, 3),
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    torch.manual_seed(542)
    heads = 4
    key, value, updates = shape

    def rows(*shape: int) -> Tensor:
        return torch.randn(1, sum(docs), *shape, dtype=dtype).cuda()

    q, k, v = rows(heads, key), rows(heads * updates, key), rows(heads * updates, value)
    full = q, k, v, rows(heads), rows(heads * updates) - 2
    for x in full:
        x.requires_grad_()
    # Slow decay and weak updates preserve a signal across several ranks.
    scan = partial(
        delta_rule,
        log_decay=torch.linspace(-8, -5, heads, device="cuda"),
        dt_bias=torch.zeros(heads, dtype=dtype, device="cuda"),
        num_householder=updates,
    )
    dy = rows(heads, value)
    if final_loss:
        # Earlier ranks must receive the entire signal through their final states.
        for doc in dy.split(docs, dim=1):
            doc[:, :-16].zero_()
    expected = scan(*full, widths=docs)
    gradients = torch.autograd.grad(expected, full, dy)

    indices = torch.arange(sum(docs), device="cuda").split(docs)
    for group in groups:
        widths = tuple(n // group.size() for n in docs)
        part = torch.cat([doc.chunk(group.size())[group.rank()] for doc in indices])
        local = tuple(x[:, part].detach().requires_grad_() for x in full)
        run = partial(scan, *local, group=group, widths=widths)
        out = run()
        actual = torch.autograd.grad(out, local, dy[:, part])
        replay = run(recompute_gdp=True)
        repeated = torch.autograd.grad(replay, local, dy[:, part])
        _assert_bits(out, expected[:, part])
        _assert_bits(replay, out)
        for name, grad, again, ref in zip(
            ("q", "k", "v", "decay", "beta"), actual, repeated, gradients, strict=True
        ):
            _assert_bits(grad, again)
            want = ref[:, part].float()
            error = (grad.float() - want).norm()
            assert error <= 0.02 * want.norm(), f"CP{group.size()} {name}"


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
        # Exercise cuDNN's other backward kernel and the opposite state aspect ratio.
        _compare(
            (world,),
            (8, 264),
            final_loss=False,
            shape=(64, 128, 2),
            dtype=torch.float16,
        )
        # Exercise FLA on the same inputs when cuDNN doesn't cover the layout.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "loom.kernels.attention.recurrent.gdp_cudnn.supported", lambda *_: False
            )
            _compare((pair, world), (256, 512), final_loss=True)
            _compare((pair, world), (8, 264, 1024), final_loss=False)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=4, dedicated=True, sm=(100, 103))
def test_gdp_state_handoff(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=4)
