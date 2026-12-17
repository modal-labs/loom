from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments, _deterministic_training
from loom.kernels.attention._testing import reference_attention
from loom.kernels.attention.cp_attention import context_parallel_attention
from loom.kernels.attention.cp_layout import document_zigzag_spans


def _reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lengths: tuple[int, ...],
    scale: float,
    window: int | None,
    sinks: Tensor | None,
) -> Tensor:
    # Evaluate the entire row in high precision with an explicit document mask.
    seq = q.size(1)
    groups = q.size(2) // k.size(2)
    k, v = (t.repeat_interleave(groups, dim=2) for t in (k, v))
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    logits = torch.einsum("bqhd,bkhd->bhqk", q.to(acc_dtype), k.to(acc_dtype)) * scale
    pos = torch.arange(seq, device=q.device)
    doc = torch.bucketize(
        pos, torch.tensor(lengths, device=q.device).cumsum(0), right=True
    )
    visible = (pos[:, None] >= pos) & (doc[:, None] == doc)
    if window is not None:
        visible &= pos[:, None] - pos < window
    logits = logits.masked_fill(~visible, -torch.inf)
    if sinks is not None:
        sink = sinks.to(acc_dtype).view(1, -1, 1, 1).expand(*logits.shape[:-1], 1)
        logits = torch.cat((logits, sink), dim=-1)
    probs = logits.softmax(dim=-1)[..., :seq]
    return torch.einsum("bhqk,bkhd->bqhd", probs, v.to(acc_dtype))


def _check_case(
    rank: int,
    device: torch.device,
    docs: tuple[int, ...],
    heads: tuple[int, int],
    *,
    batch: int = 1,
    window: int | None = None,
    sink_mode: Literal["trainable", "frozen"] | None = None,
    mixed_requires_grad: bool = False,
    deterministic: bool = False,
) -> None:
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float64
    dim, dv = (64, 64) if cuda else (6, 5)
    scale = 0.73 / dim**0.5
    seq = sum(docs)
    generator = torch.Generator().manual_seed(155)

    def sample(shape: tuple[int, ...]) -> Tensor:
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    query_heads, kv_heads = heads
    q, k, v = (
        sample((batch, seq, h, d)).requires_grad_()
        for h, d in ((query_heads, dim), (kv_heads, dim), (kv_heads, dv))
    )
    sinks = (
        sample((query_heads,)).requires_grad_(sink_mode == "trainable")
        if sink_mode is not None
        else None
    )
    upstream = sample((batch, seq, query_heads, dv))
    packed = (
        PackedDocuments.from_lengths(docs, device=device) if len(docs) > 1 else None
    )
    positions = torch.arange(seq, device=device)
    # Construct rank ownership from global positions independently of Loom.
    owned = []
    for document in positions.split(docs):
        blocks = document.chunk(2 * dist.get_world_size())
        owned.extend((blocks[rank], blocks[-1 - rank]))
    positions = torch.cat(owned)
    local_trainable = not mixed_requires_grad or rank == 1
    local_qkv = [
        t.detach().index_select(1, positions).requires_grad_(local_trainable)
        for t in (q, k, v)
    ]
    local_sinks = (
        sinks.detach().clone().requires_grad_(sinks.requires_grad)
        if sinks is not None
        else None
    )
    local_upstream = upstream.index_select(1, positions)

    def compute() -> Tensor:
        output = context_parallel_attention(
            local_qkv[0],
            local_qkv[1],
            local_qkv[2],
            group=dist.group.WORLD,
            packed=packed,
            scaling=scale,
            sliding_window=window,
            sinks=local_sinks,
        )
        if torch.is_grad_enabled():
            output.backward(local_upstream)
        return output

    if deterministic:
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            # Scoring and training share the packed KV maps and FA4 offsets.
            if cuda and window is None:
                with torch.inference_mode():
                    compute()
            first = compute()
            leaves = [
                t
                for t in [*local_qkv, local_sinks]
                if t is not None and t.requires_grad
            ]
            first_grads = [p.grad for p in leaves]
            for p in leaves:
                p.grad = None
            output = compute()
            assert torch.equal(first, output)
            for p, grad in zip(leaves, first_grads, strict=True):
                assert p.grad is not None and grad is not None
                assert torch.equal(p.grad, grad)
        finally:
            torch.use_deterministic_algorithms(previous)
    else:
        output = compute()
    ref = _reference(q, k, v, docs, scale, window, sinks)
    ref.backward(upstream.to(ref.dtype))
    checks = {"out": (output, ref.index_select(1, positions))}
    if local_trainable:
        for name, actual, expected in zip(
            ("dq", "dk", "dv"), local_qkv, (q, k, v), strict=True
        ):
            assert actual.grad is not None and expected.grad is not None
            checks[name] = (actual.grad, expected.grad.index_select(1, positions))
    if local_sinks is not None and local_sinks.requires_grad:
        assert local_sinks.grad is not None
        assert sinks is not None and sinks.grad is not None
        dist.all_reduce(local_sinks.grad)
        checks["dsink"] = local_sinks.grad, sinks.grad
    for name, (actual, expected) in checks.items():
        if cuda:
            diff = (
                actual.float() - expected.float()
            ).norm() / expected.float().norm().clamp_min(1e-8)
            assert diff < 0.035, f"{name} relative L2 on rank {rank}: {diff.item()}"
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)


def _check_cpu_layouts(rank: int) -> None:
    device = torch.device("cpu")
    # Frozen rank 0 must still return gradients to remote KV owners.
    _check_case(rank, device, (64,), (3, 1), batch=2, mixed_requires_grad=True)
    _check_case(
        rank, device, (28, 64), (4, 1), sink_mode="trainable", deterministic=True
    )
    _check_case(rank, device, (32, 60, 68), (8, 2), window=47, sink_mode="trainable")
    _check_case(rank, device, (128,), (3, 1), batch=2)


@_deterministic_training()
def _check_packed_isolation(
    device: torch.device, group: dist.ProcessGroup | None
) -> None:
    # Cross FA4's short-sequence and grouped KV scheduling thresholds. Keep
    # the same uneven GQA ratio and mirrored CP layout in the Gloo test.
    if device.type == "cuda":
        widths = (128, 2546, 66) + (130,) * 61
        dim, dtype = 256, torch.bfloat16
    else:
        widths = (8, 38, 12)
        dim, dtype = 8, torch.float64
    cp = group.size() if group is not None else 1
    docs = tuple(n * cp for n in widths)
    torch.manual_seed(57 + (group.rank() if group is not None else 0))
    q, k, v, dy = (
        torch.randn(1, sum(widths), heads, dim, device=device, dtype=dtype)
        for heads in (24, 4, 4, 24)
    )

    def run(lengths: tuple[int, ...], rows: slice) -> tuple[Tensor, ...]:
        inputs = tuple(x[:, rows].requires_grad_() for x in (q, k, v))
        packed = PackedDocuments.from_lengths(lengths, device)

        def attend() -> Tensor:
            return context_parallel_attention(
                *inputs, group=group, packed=packed, batch_invariant=True
            )

        with torch.inference_mode():
            scores = attend()
        output = attend()
        torch.testing.assert_close(scores, output, rtol=0, atol=0)
        return output.detach(), *torch.autograd.grad(output, inputs, dy[:, rows])

    packed = run(docs, slice(None))
    for i in (0, 1, 2):
        rows = slice(sum(widths[:i]), sum(widths[: i + 1]))
        solo = run((docs[i],), rows)
        for actual, expected in zip(packed, solo, strict=True):
            torch.testing.assert_close(actual[:, rows], expected, rtol=0, atol=0)


@pytest.mark.gpu(sm=(90, 100, 103))
def test_fa4_packed_isolation() -> None:
    pytest.importorskip("flash_attn.cute")
    _check_packed_isolation(torch.device("cuda"), None)


@torch.no_grad()
def _check_sliding_prefix(device: torch.device, group: dist.ProcessGroup) -> None:
    """GPT-OSS sink attention must keep a prefix stable as CP cuts move."""
    torch.manual_seed(483)
    inputs = tuple(
        torch.randn(1, 1548, heads, 64, device=device, dtype=torch.bfloat16)
        for heads in (16, 2, 2)
    )
    sinks = torch.randn(16, device=device, dtype=torch.bfloat16)
    full = context_parallel_attention(
        *inputs,
        group=None,
        packed=PackedDocuments.from_lengths((1548,), device),
        sliding_window=128,
        sinks=sinks,
        batch_invariant=True,
    )
    # The packed prefix starts off a KV tile boundary. Its second query
    # span discards a different number of sliding-window keys on each rank.
    docs = (84, 1032)
    spans = document_zigzag_spans(docs, group.size(), group.rank())
    owned = torch.cat([torch.arange(i, j, device=device) for i, j in spans])
    local = tuple(torch.cat((x[:, :84], x), dim=1)[:, owned] for x in inputs)
    prefix = context_parallel_attention(
        *local,
        group=group,
        packed=PackedDocuments.from_lengths(docs, device),
        sliding_window=128,
        sinks=sinks,
        batch_invariant=True,
    )
    rows = owned[owned >= 84] - 84
    torch.testing.assert_close(prefix[:, -len(rows) :], full[:, rows], rtol=0, atol=0)


def _worker(rank: int, rendezvous: str, cuda: bool) -> None:
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=6),
    )
    try:
        # The window crosses several mirrored chunk boundaries.
        _check_case(
            rank, device, (76, 144, 36), (8, 4), window=53, sink_mode="trainable"
        )
        _check_packed_isolation(device, dist.group.WORLD)
        if cuda:
            assert dist.group.WORLD is not None
            _check_sliding_prefix(device, dist.group.WORLD)
        # Gloo covers additional layouts without compiling more FA4 variants.
        if not cuda:
            _check_cpu_layouts(rank)
        # Only FA4 needs enough tiles to trigger packing full query groups.
        # Keep the same GQA ratios, mirrored shards and window crossing on CPU.
        docs = (4,) * 40 + (32, 60, 524) if cuda else (4, 12, 68)
        for window, heads in ((None, (16, 2)), (128 if cuda else 16, (16, 4))):
            _check_case(
                rank,
                device,
                docs,
                heads,
                sink_mode="frozen",
                window=window,
                deterministic=True,
            )
    finally:
        dist.destroy_process_group()


@reference_attention()
def _gloo_worker(rank: int, rendezvous: str) -> None:
    _worker(rank, rendezvous, False)


def test_context_parallel_attention_gloo(tmp_path: Path) -> None:
    run_cpu_workers(_gloo_worker, (tmp_path / "gloo").as_uri())


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
def test_context_parallel_attention_fa4_nccl(tmp_path: Path) -> None:
    pytest.importorskip("flash_attn.cute")
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), True), nprocs=2)


def test_context_parallel_attention_rejects_local_packed_offsets() -> None:
    q = torch.empty(1, 8, 2, 8)
    packed = PackedDocuments.from_lengths((4,), "cpu")
    with pytest.raises(ValueError, match="full sequence"):
        context_parallel_attention(q, q, q, group=None, packed=packed)


def test_context_parallel_attention_requires_accelerated_device() -> None:
    q = torch.empty(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Hopper"):
        context_parallel_attention(q, q, q, group=None)
