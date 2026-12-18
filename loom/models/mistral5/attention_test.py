from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.engine import PackedDocuments, _deterministic_training
from loom.kernels.attention.cp_layout import document_zigzag_spans
from loom.kernels.attention.sparse_mla.sparse_mqa import sparse_mqa
from loom.parallelism import ContextShard

from .attention import Attention, Indexer
from .checkpoint import Mistral5Config


def _dense(layer: Attention, doc: Tensor) -> Tensor:
    """Form a full causal mask and sparsify it one query at a time."""
    index = layer.indexer
    iq = index.wq_b(index.q_input_norm(doc)).unflatten(-1, (index.heads, -1))
    ik = index.k_norm(index.wk(doc))
    logits = torch.einsum("thd,sd->ths", iq, ik).relu()
    rank = torch.einsum("ths,th->ts", logits, index.weights_proj(doc))
    keep = torch.zeros_like(rank, dtype=torch.bool)
    for i, row in enumerate(rank):
        order = row[: i + 1].argsort(stable=True, descending=True)
        keep[i, order[: index.topk]] = True
    q = layer.wq(doc).unflatten(-1, (layer.heads, -1))
    score = torch.einsum("thd,sd->hts", q, layer.wk(doc)) * q.size(-1) ** -0.5
    attn = score.masked_fill(~keep, -torch.inf).softmax(-1)
    out = torch.einsum("hts,sd->thd", attn, layer.wv(doc))
    return layer.wo(out.flatten(1))


def test_sparse_mqa_packing() -> None:
    torch.manual_seed(232)
    config = Mistral5Config(hidden_size=32, n_heads=4, head_dim=8, index_topk=5)
    layer = Attention(config)
    x = torch.randn(39, 32)
    lengths = (2, 31, 6)
    expected = torch.cat([_dense(layer, doc) for doc in x.split(lengths)])
    y = layer(x[None], PackedDocuments.from_lengths(lengths, "cpu"))
    torch.testing.assert_close(y[0], expected)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("heads", [16, 32])
def test_sparse_mqa_disjoint_backward(heads: int) -> None:
    # A sparse suffix and a short causal prefix cross the H16 backward split.
    torch.manual_seed(192)
    with torch.device("cuda"):
        q = torch.randn(64, heads, 256, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(50032, 512, dtype=q.dtype, requires_grad=True)
        dy = torch.randn_like(q)
        col = torch.arange(2048, dtype=torch.int32)
        row = torch.arange(32, dtype=torch.int32)[:, None]
        prefix = torch.where(col <= row, col + 50000, -1)
        ids = torch.cat((row + 23 * col, prefix))
        k, v = kv.float()[ids].chunk(2, dim=-1)
        scores = (q.float() @ k.mT / 16).masked_fill(ids[:, None] < 0, -torch.inf)
        expected = scores.softmax(-1) @ v
        ref = torch.autograd.grad(expected, (q, kv), dy.float())
    with _deterministic_training():
        y = sparse_mqa(q, kv, ids, regions=((32, 50000), (32, 32)))
        short = sparse_mqa(q[32:], kv, prefix[:, :32])
        torch.testing.assert_close(y[32:], short, rtol=0, atol=0)
        grads = torch.autograd.grad(y, (q, kv), dy, retain_graph=True)
        replay = torch.autograd.grad(y, (q, kv), dy)
    for a, b in zip((y, *grads), (expected, *ref), strict=True):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
    for a, b in zip(grads, replay, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("heads", [4, 8])
def test_indexer_ties_and_document_offsets(heads: int) -> None:
    config = Mistral5Config(hidden_size=256, index_n_heads=heads)
    indexer = Indexer(config).cuda().bfloat16()
    torch.nn.init.zeros_(indexer.weights_proj.weight)
    x = torch.randn(53, 256, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(2199, 128, device="cuda", dtype=torch.bfloat16)
    actual = indexer(x, keys, ((9, 9), (44, 2190)))
    assert actual[8, :10].tolist() == [*range(9), -1]
    assert torch.all(actual[9:] == torch.arange(9, 2057, device=x.device))


def _cp_worker(rank: int, url: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=url, rank=rank, world_size=2)
    try:
        torch.manual_seed(135)
        group = dist.group.WORLD
        assert group is not None
        # Only the outer rank needs pruning. Both must exchange index keys.
        lengths = (36, 2600, 128)
        packed = PackedDocuments.from_lengths(lengths, "cuda")
        spans = document_zigzag_spans(lengths, 2, rank)
        owned = torch.cat([torch.arange(i, j, device="cuda") for i, j in spans])
        cp = ContextShard(
            group, packed.position_ids[:, owned], packed, spans[0][0], sum(lengths)
        )
        with _deterministic_training():
            layer = Attention(Mistral5Config(hidden_size=256)).bfloat16().cuda()
            x = torch.randn(1, sum(lengths), 256).bfloat16().cuda().requires_grad_()
            dy = torch.randn_like(x)
            full = layer(x, packed)
            (dx,) = torch.autograd.grad(full, x, dy)
            local = x[:, owned].detach().requires_grad_()
            part = layer(local, cp=cp)
            (grad,) = torch.autograd.grad(part, local, dy[:, owned])
            torch.testing.assert_close(part, full[:, owned], rtol=0, atol=0)
            ref = dx[:, owned].float()
            assert (grad.float() - ref).norm() < 0.02 * ref.norm()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_sparse_mqa_zigzag_packed_prefix(tmp_path: Path) -> None:
    mp.spawn(_cp_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
