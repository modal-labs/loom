from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.engine import PackedDocuments
from loom.kernels.cp_attention import context_parallel_attention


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
    shards: tuple[int, ...],
    docs: tuple[int, ...],
    heads: tuple[int, int],
    *,
    strategy: Literal["ulysses", "all-gather"],
    sequence_layout: Literal["contiguous", "zigzag"] = "contiguous",
    batch: int = 1,
    window: int | None = None,
    sink_mode: Literal["trainable", "frozen"] | None = None,
    mixed_requires_grad: bool = False,
    deterministic: bool = False,
    schedule_query: bool = False,
) -> None:
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float64
    dim, dv = (64, 64) if cuda else (6, 5)
    scale = 0.73 / dim**0.5
    seq = sum(shards)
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
    if sequence_layout == "zigzag":
        # Construct rank ownership from global positions independently of Loom.
        owned = []
        for document in positions.split(docs):
            blocks = document.chunk(2 * len(shards))
            owned.extend((blocks[rank], blocks[-1 - rank]))
        positions = torch.cat(owned)
    else:
        positions = positions.split(shards)[rank]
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
    gather_stream = torch.cuda.Stream(device) if cuda and schedule_query else None

    def produce_query() -> Tensor:
        return local_qkv[0].clone()

    def compute() -> Tensor:
        output = context_parallel_attention(
            produce_query if schedule_query else local_qkv[0],
            local_qkv[1],
            local_qkv[2],
            group=dist.group.WORLD,
            packed=packed,
            sequence_lengths=shards if shards[0] != shards[1] else None,
            scaling=scale,
            sliding_window=window,
            sinks=local_sinks,
            backend="fa4" if cuda else "torch",
            strategy=strategy,
            sequence_layout=sequence_layout,
            gather_stream=gather_stream,
            split_query=schedule_query,
        )
        output.backward(local_upstream)
        return output

    if deterministic:
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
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
            checks[name] = (actual.grad, expected.grad.index_select(1, positions))
    if local_sinks is not None and local_sinks.requires_grad:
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
        for strategy in ("ulysses", "all-gather"):
            # The window on rank 1 crosses an uneven shard inside the middle document.
            _check_case(
                rank,
                device,
                (127, 130),
                (77, 143, 37),
                (8, 4),
                strategy=strategy,
                window=53,
                sink_mode="trainable",
            )
            # Rank 0 must contribute its upstream gradient to remote KV owners
            # even when every local projection is frozen. MQA has one KV head.
            _check_case(
                rank,
                device,
                (32, 32),
                (64,),
                (3, 1),
                strategy=strategy,
                batch=2,
                mixed_requires_grad=True,
            )
            _check_case(
                rank,
                device,
                (47, 42),
                (26, 63),
                (4, 1),
                strategy=strategy,
                sink_mode="trainable",
                deterministic=True,
            )
        # Each rank owns two mirrored pieces of every physical document.
        _check_case(
            rank,
            device,
            (80, 80),
            (32, 60, 68),
            (8, 2),
            strategy="all-gather",
            sequence_layout="zigzag",
            window=47,
            sink_mode="trainable",
        )
        _check_case(
            rank,
            device,
            (64, 64),
            (128,),
            (3, 1),
            strategy="all-gather",
            sequence_layout="zigzag",
            batch=2,
        )
        # Mix partial tiles with enough independent sequences to pack full
        # query groups on Blackwell. Exercise two different GQA ratios.
        docs = (4,) * 40 + (32, 60, 524)
        for window, heads in ((None, (16, 2)), (128, (16, 4))):
            _check_case(
                rank,
                device,
                (sum(docs) // 2,) * 2,
                docs,
                heads,
                strategy="all-gather",
                sequence_layout="zigzag",
                sink_mode="frozen",
                window=window,
                deterministic=True,
                schedule_query=True,
            )
    finally:
        dist.destroy_process_group()


def test_context_parallel_attention_gloo(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(), False), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_context_parallel_attention_fa4_nccl(tmp_path: Path) -> None:
    if torch.cuda.get_device_capability()[0] not in (9, 10, 11):
        pytest.skip("FA4 training requires Hopper or datacenter Blackwell")
    pytest.importorskip("flash_attn.cute")
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), True), nprocs=2)


def test_context_parallel_attention_rejects_local_packed_offsets() -> None:
    q = torch.empty(1, 8, 2, 8)
    packed = PackedDocuments.from_lengths((4,), "cpu")
    with pytest.raises(ValueError, match="full sequence"):
        context_parallel_attention(q, q, q, group=None, packed=packed)


@pytest.mark.parametrize(
    ("window", "with_sinks"), [(None, True), (23, True), (None, False)]
)
def test_tiled_torch_attention_bounds_saved_activations(
    monkeypatch: pytest.MonkeyPatch, window: int | None, with_sinks: bool
) -> None:
    from loom.kernels import torch_attention as fallback

    # Force several tile boundaries on a small CPU case so CI checks both axes.
    monkeypatch.setattr(fallback, "_SCORE_ELEMENTS", 2048)
    monkeypatch.setattr(fallback, "_QUERY_TOKENS", 16)
    seq = 79
    generator = torch.Generator().manual_seed(818)
    q, k, v = [
        torch.randn(
            2, seq, heads, dim, generator=generator, dtype=torch.float64
        ).requires_grad_()
        for heads, dim in ((4, 7), (2, 7), (2, 5))
    ]
    sinks = (
        torch.randn(4, generator=generator, dtype=q.dtype).requires_grad_()
        if with_sinks
        else None
    )
    leaves = (q, k, v) if sinks is None else (q, k, v, sinks)
    input_storages = {t.untyped_storage().data_ptr() for t in leaves}

    def audit_saved(t: Tensor) -> Tensor:
        # Checkpointing only saves views of inputs and an empty checkpoint sentinel.
        assert not t.numel() or t.untyped_storage().data_ptr() in input_storages
        return t

    with torch.autograd.graph.saved_tensors_hooks(audit_saved, lambda t: t):
        actual = fallback.torch_attention(q, k, v, 0.25, window, sinks)
    expected = _reference(q, k, v, (seq,), 0.25, window, sinks)
    dy = torch.randn(actual.shape, generator=generator, dtype=actual.dtype)
    grads = torch.autograd.grad(actual, leaves, dy)
    ref = torch.autograd.grad(expected, leaves, dy)
    for a, b in zip((actual, *grads), (expected, *ref), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
