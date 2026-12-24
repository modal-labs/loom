from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from ..engine import PackedDocuments, _deterministic_training
from ..parallelism import ContextShard
from .mla import MLA, _expand_pools, _Indexer


def test_pooled_indices_include_visible_tail() -> None:
    # An incomplete pool must never enter the learned competition. Even
    # when the next complete pool loses, its unpooled suffix stays visible.
    chosen = torch.tensor([[1, 2], [0, 1], [0, 1]], dtype=torch.int32)
    result = _expand_pools(
        chosen, 4, torch.arange(15, 18, dtype=torch.int32), torch.full((3,), 2)
    )
    assert result[0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    assert result[1].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1]
    assert result[2].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 16, -1, -1]
    # With no pruning we should recover every causal row, including
    # tiny documents and a CP shard that starts between pool boundaries.
    index = _Indexer(
        SimpleNamespace(
            q_lora_rank=8,
            hidden_size=8,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=16,
            index_kpool=4,
        )
    )
    x = torch.randn(1, 10, 8)
    ids = index(x, x, torch.randn(1, 14, 16), None, ((2, 2), (8, 12)))
    for i, row in enumerate(ids):
        lo, hi = (0, i + 1) if i < 2 else (2, i + 5)
        assert row[row >= 0].tolist() == list(range(lo, hi))
    # On CP2 rank 1, two runs per document share one prefix, with the
    # first run of each document ending inside a pool.
    lengths = ((3, 6), (3, 9), (2, 4), (2, 6))
    keys = torch.randn(1, 15, 16)
    full = index(x, x, keys, None, lengths, zigzag=True)
    fast = index(x, x, keys[..., :0], None, lengths, zigzag=True)
    assert torch.equal(fast, full)
    for i, row in enumerate(fast):
        lo, hi = (0, i + 4) if i < 6 else (9, i + 6)
        assert row[row >= 0].tolist() == list(range(lo, hi))


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_absorbed_attention_matches_expanded_kv(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        _compare(rank, sparse=True, loop=True)
        _compare(rank, sparse=True)
        _compare(rank, sparse=True, flash=True)
        _compare(rank, sparse=False)
    finally:
        dist.destroy_process_group()


def _expanded(layer: MLA, x: Tensor, prior: Tensor | None = None) -> Tensor:
    # Independent unabsorbed MLA. For a short document every key is selected.
    def rotate(y: Tensor) -> Tensor:
        if layer.rope is None:
            return y
        pos = torch.arange(x.size(1), device=x.device)
        freq = 8_000_000.0 ** (-torch.arange(32, device=x.device) / 32)
        phase = pos[:, None] * freq
        pairs = torch.view_as_complex(y.unflatten(-1, (-1, 2)).contiguous())
        unit = torch.polar(torch.ones_like(phase), phase)
        return torch.view_as_real(pairs * unit[:, None]).flatten(-2)

    query = layer.q_b_proj(layer.q_a_layernorm(layer.q_a_proj(x)))
    q, qp = query.unflatten(-1, (layer.heads, -1)).split((layer.nope, layer.extra), -1)
    source = torch.cat((prior, x), dim=1) if prior is not None else x
    latent, kp = layer.kv_a_proj_with_mqa(source).split((512, layer.extra), -1)
    kv = layer.kv_b_proj(layer.kv_a_layernorm(latent))
    k, v = kv.unflatten(-1, (layer.heads, -1)).split((layer.nope, layer.value), -1)
    q = torch.cat((q, rotate(qp)), -1)
    rotations = [rotate(y.unsqueeze(2)).expand_as(qp) for y in kp.split(x.size(1), 1)]
    k = torch.cat((k, torch.cat(rotations, dim=1)), -1)
    scores = torch.einsum("bthd,bshd->bhts", q, k) / q.size(-1) ** 0.5
    causal = torch.full_like(scores[..., : x.size(1)], -torch.inf).triu_(1)
    if prior is not None:
        window = torch.full_like(causal, -torch.inf).tril_(-128)
        causal = torch.cat((causal, causal + window), dim=-1)
    out = torch.einsum("bhts,bshd->bthd", (scores + causal).softmax(-1), v)
    projected = out.flatten(-2)
    if layer.g_proj is not None:
        projected = projected * layer.g_proj(x).sigmoid()
    return layer.o_proj(projected)


def _compare(
    rank: int, *, sparse: bool, flash: bool = False, loop: bool = False
) -> None:
    torch.manual_seed(193)
    config = SimpleNamespace(
        num_attention_heads=64 if sparse else 96,
        kv_lora_rank=512,
        qk_nope_head_dim=256 if flash else 192 if sparse else 128,
        qk_rope_head_dim=0 if flash else 64,
        v_head_dim=256 if sparse else 128,
        mla_use_output_gate=not sparse,
        mla_use_nope=not sparse,
        hidden_size=128,
        q_lora_rank=64,
        index_n_heads=32,
        index_head_dim=128,
        index_kpool=4 if flash else 1,
        index_topk=2048 if sparse else 0,
        indexer_types=["full", "shared"],
        rope_parameters={"rope_theta": 8_000_000.0},
    )
    device = torch.device("cuda", rank)
    layers = [
        MLA(config, i).requires_grad_(False).to(device, torch.bfloat16) for i in (0, 1)
    ]
    if loop:
        layers[1] = layers[0]
    if flash or loop:
        # The hard index selection has no gradient from the token loss.
        first = layers[0].requires_grad_(True)
        assert first.indexer is not None
        first.indexer.requires_grad_(False)
    refs = [layer.float() for layer in deepcopy(layers)]
    params = [p for p in layers[0].parameters() if p.requires_grad]
    ref_params = [p for p in refs[0].parameters() if p.requires_grad]
    docs = (20, 144 if loop else 64, 24)
    widths = (sum(docs) // 2,) * 2
    part = torch.cat(
        [
            doc.chunk(4)[slot]
            for doc in torch.arange(sum(docs), device=device).split(docs)
            for slot in (rank, 3 - rank)
        ]
    )
    start = rank * (docs[0] // 4)
    x = (
        torch.randn(1, sum(docs), 128, device=device, dtype=torch.bfloat16)
        .float()
        .requires_grad_()
    )
    dy = torch.randn_like(x).bfloat16()
    expected = torch.cat(
        [
            _expanded(refs[1], _expanded(refs[0], row), row if loop else None)
            for row in x.split(docs, 1)
        ],
        1,
    )
    reference, *ref_grads = torch.autograd.grad(expected, (x, *ref_params), dy.float())

    packed = PackedDocuments.from_lengths(docs, device)
    group = dist.group.WORLD
    assert group is not None
    shard = ContextShard(
        group, packed.position_ids[:, part], packed, start, sum(docs), widths
    )
    local = x[:, part].detach().bfloat16().requires_grad_()
    cached = None

    def forward(t: Tensor) -> tuple[Tensor, Tensor | None]:
        nonlocal cached
        out, cached, prior = layers[0].forward_with_kv(t, None, shard, cached)
        return out, prior

    with _deterministic_training():
        if not sparse:
            with torch.no_grad():
                full_heads, _ = forward(local)
            layers[0].checkpoint_heads = True
        y, prior = checkpoint(forward, local, use_reentrant=False)
        if not sparse:
            torch.testing.assert_close(y, full_heads, rtol=0, atol=0)
        if loop:
            assert prior is not None
            out, shared, _ = layers[1].forward_with_kv(
                y, None, shard, cached, (prior, 128)
            )
        else:
            out, shared = layers[1](y, None, shard, cached)
        assert (cached is not None) == sparse
        assert shared is cached
        dx, *grads = torch.autograd.grad(out, (local, *params), dy[:, part])
    for actual, wanted in ((out, expected[:, part]), (dx, reference[:, part])):
        assert (actual.float() - wanted).norm() < 0.03 * wanted.norm()
    for local_grad, wanted in zip(grads, ref_grads, strict=True):
        actual = local_grad.float()
        dist.all_reduce(actual)
        assert (actual - wanted).norm() < 0.03 * wanted.norm()
