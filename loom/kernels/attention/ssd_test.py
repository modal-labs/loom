from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.nn import functional as F

from .ssd import SSD, Segments, local_segments

NAMES = "out", "dv", "db", "dc", "ddt", "ddecay", "dz", "ddown"
Shape = tuple[int, int, int, int]


@pytest.fixture(autouse=True)
def _exact_dot(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tensor cores run FP32 dot products in TF32, which keeps 10 mantissa bits.
    # Training is BF16; this only lets the FP32 comparison below stay tight.
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")


def _inputs(shape: Shape, tokens: int, rank: int = 4) -> list[Tensor]:
    heads, dim, state, groups = shape
    g = torch.Generator().manual_seed(tokens)
    v, z, dout = (torch.randn(1, tokens, heads * dim, generator=g) / 2 for _ in "vzo")
    b, c = (torch.randn(1, tokens, groups * state, generator=g) / 2 for _ in "bc")
    dt = torch.rand(1, tokens, heads, generator=g) * 0.3 + 0.01
    # Slow decay keeps the gradient from later documents and ranks visible.
    decay = -dt * torch.rand(heads, generator=g) * 0.3
    down = torch.randn(rank, heads * dim, generator=g) / 10
    skip = torch.randn(heads, generator=g)
    gain = torch.rand(heads * dim, generator=g) + 0.5
    dlow = torch.randn(1, tokens, rank, generator=g) / 2
    return [v, b, c, dt, decay, z, down, skip, gain, dout, dlow]


def _recurrence(args: list[Tensor], lengths: tuple[int, ...], groups: int) -> Tensor:
    v, b, c, dt, decay, z, _, skip, gain = (t.double() for t in args)
    tokens, heads = dt.shape[1:]
    x = v.view(tokens, heads, -1)
    k, q = (
        t.view(tokens, groups, -1).repeat_interleave(heads // groups, 1) for t in (b, c)
    )
    ys = []
    start = 0
    for length in lengths:
        state = x.new_zeros(heads, k.size(-1), x.size(-1))
        for t in range(start, start + length):
            update = k[t, :, :, None] * (x[t] * dt[0, t, :, None])[:, None]
            state = decay[0, t].exp()[:, None, None] * state + update
            ys.append((state * q[t, :, :, None]).sum(1))
        start += length
    y = (torch.stack(ys) + x * skip[:, None]).flatten(1)
    gated = (y * F.silu(z[0])).view(tokens, groups, -1)
    return (F.rms_norm(gated, gated.shape[-1:], eps=1e-5).flatten(1) * gain)[None]


def _scan(
    args: list[Tensor],
    owned: slice,
    segments: Segments,
    group: dist.ProcessGroup | None,
    groups: int,
    device: torch.device,
) -> list[Tensor]:
    local = [t[:, owned].contiguous().to(device).requires_grad_() for t in args[:6]]
    down, skip, gain = (t.to(device) for t in args[6:9])
    dout, dlow = (t[:, owned].to(device) for t in args[9:])
    down.requires_grad_()
    out, low = SSD.apply(*local, down, skip, gain, segments, group, groups, 1e-5)
    ((out * dout).sum() + (low * dlow).sum()).backward()
    grads = [t.grad for t in (*local, down)]
    assert all(grad is not None for grad in grads)
    return [out.detach(), *(grad for grad in grads if grad is not None)]


def _error(got: Tensor, want: Tensor) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm()).item()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    ("shape", "lengths"),
    [
        ((4, 16, 32, 2), (200,)),
        ((4, 16, 32, 2), (7, 65, 3, 130)),
        # Nemotron 3 Nano-4B's head width is not a power of two.
        ((12, 80, 128, 4), (100, 64, 1, 63)),
    ],
)
def test_ssd_matches_recurrence(shape: Shape, lengths: tuple[int, ...]) -> None:
    device = torch.device("cuda")
    args = _inputs(shape, sum(lengths))
    got = _scan(args, slice(None), Segments(lengths), None, shape[3], device)

    leaves = [t.double().requires_grad_() for t in args[:7]]
    want = _recurrence([*leaves, *args[7:9]], lengths, shape[3])
    loss = (want * args[9]).sum() + (F.linear(want, leaves[6]) * args[10]).sum()
    loss.backward()
    expected = [want.detach(), *(t.grad for t in leaves)]
    for name, a, e in zip(NAMES, got, expected, strict=True):
        assert e is not None and _error(a.cpu(), e) < 1e-5, name


def _worker(rank: int, path: str, nprocs: int) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=nprocs, init_method=path)
    try:
        group = dist.group.WORLD
        assert group is not None
        shape = 4, 16, 32, 2
        cases = {
            # Uneven shards, a one-token rank inside a document, aligned splits
            # and a document that passes through a whole rank.
            2: (((7, 65, 3), (24, 51)), ((300,), (130, 170)), ((90, 90), (90, 90))),
            3: (
                ((7, 65, 3), (24, 1, 50)),
                ((40, 200, 60), (100, 100, 100)),
                ((10, 500, 90), (130, 270, 200)),
            ),
        }[nprocs]
        for documents, widths in cases:
            args = _inputs(shape, sum(documents))
            want = _scan(args, slice(None), Segments(documents), None, 2, device)
            start = sum(widths[:rank])
            owned = slice(start, start + widths[rank])
            segments = local_segments(documents, widths, rank)
            aligned = documents == widths
            got = _scan(args, owned, segments, None if aligned else group, 2, device)
            dist.all_reduce(got[-1], group=group)
            for name, a, e in zip(NAMES, got, want, strict=True):
                e = e if name == "ddown" else e[:, owned]
                assert _error(a, e) < 1e-5, (name, documents, widths)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, sm_min=90)
def test_ssd_shares_state_between_two_ranks(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "cp").as_uri(), 2), nprocs=2)


@pytest.mark.gpu(count=3, sm_min=90)
def test_ssd_carries_state_through_a_rank(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "cp").as_uri(), 3), nprocs=3)
