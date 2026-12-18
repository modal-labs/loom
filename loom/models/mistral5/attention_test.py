from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments, _deterministic_training
from loom.kernels.attention.cp_layout import document_zigzag_spans
from loom.kernels.attention.sparse_mla.sparse_mqa import sparse_mqa
from loom.parallelism import ContextShard

from .attention import Attention
from .checkpoint import PRESETS, Mistral5Config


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


def _small(topk: int) -> Attention:
    layer = Attention(
        Mistral5Config(
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=topk,
        )
    )

    # CPU BLAS changes the dot-product order for very short documents.
    # Reduce each row in a fixed order to isolate the attention packing check.
    def project(module: torch.nn.Module, args: tuple[Tensor, ...], _: Tensor) -> Tensor:
        assert isinstance(module, torch.nn.Linear) and module.bias is None
        return (args[0].unsqueeze(-2) * module.weight).sum(-1)

    for module in layer.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_hook(project)
    return layer


@pytest.mark.parametrize("topk", [5, 128])
def test_sparse_mqa_packing(topk: int) -> None:
    torch.manual_seed(232)
    layer = _small(topk)
    x = torch.randn(1, 39, 32, requires_grad=True)
    packed = PackedDocuments.from_lengths((2, 31, 6), "cpu")
    docs = x[0].split(packed.physical_lengths)
    expected = torch.cat([_dense(layer, doc) for doc in docs])[None]
    y = layer(x, packed)
    torch.testing.assert_close(y, expected)
    with torch.no_grad():
        separate = torch.cat([layer(doc[None]) for doc in docs], dim=1)
        torch.testing.assert_close(y, separate, rtol=0, atol=0)
    dy = torch.randn_like(y)
    params = [x] + [p for p in layer.parameters() if p.requires_grad]
    grads = torch.autograd.grad(y, params, dy)
    reference = torch.autograd.grad(expected, params, dy)
    torch.testing.assert_close(grads, reference)
    assert all(not p.requires_grad for p in layer.indexer.parameters())


def _check_cp(layer: Attention, lengths: tuple[int, ...]) -> None:
    layer.requires_grad_(False)
    weight = layer.wq.weight
    group = dist.group.WORLD
    assert group is not None
    packed = PackedDocuments.from_lengths(lengths, weight.device)
    spans = document_zigzag_spans(lengths, group.size(), group.rank())
    owned = torch.cat([torch.arange(lo, hi, device=weight.device) for lo, hi in spans])
    cp = ContextShard(
        group, packed.position_ids[:, owned], packed, spans[0][0], sum(lengths)
    )
    x = weight.new_empty(1, sum(lengths), weight.size(1)).normal_().requires_grad_()
    dy = torch.randn_like(x)
    full = torch.cat([layer(doc) for doc in x.split(lengths, dim=1)], dim=1)
    (dx,) = torch.autograd.grad(full, x, dy)
    local = x[:, owned].detach().requires_grad_()
    part = layer(local, cp=cp)
    (grad,) = torch.autograd.grad(part, local, dy[:, owned])
    torch.testing.assert_close(part, full[:, owned], rtol=0, atol=0)
    ref = dx[:, owned].float()
    if weight.is_cuda:
        assert (grad.float() - ref).norm() < 0.02 * ref.norm()
    else:
        torch.testing.assert_close(grad, ref)


def _cp_worker(rank: int, url: str, gpu: bool) -> None:
    torch.set_num_threads(1)
    if gpu:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if gpu else "gloo", init_method=url, rank=rank, world_size=2
    )
    try:
        torch.manual_seed(135)
        with _deterministic_training():
            # The inner rank only sees prefixes shorter than the budget
            # but must still send index keys to the outer rank.
            if gpu:
                for preset in PRESETS.values():
                    layer = Attention(preset.config).bfloat16().cuda()
                    _check_cp(layer, (36, 2600, 128))
            else:
                for budget in (5, 22, 64):
                    _check_cp(_small(budget), (16, 28, 8))
    finally:
        dist.destroy_process_group()


def test_sparse_mqa_zigzag(tmp_path: Path) -> None:
    run_cpu_workers(_cp_worker, (tmp_path / "gloo").as_uri(), False)


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_sparse_mqa_zigzag_packed_prefix(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _cp_worker, args=((tmp_path / "nccl").as_uri(), True), nprocs=2
    )


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("heads", [16, 32])
def test_sparse_mqa_gradients_and_prefix(heads: int) -> None:
    torch.manual_seed(109)
    with torch.device("cuda"):
        n, context = 83, 2208
        q = torch.randn(n, heads, 256, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(context, 512, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(q)
        cols = torch.arange(context)
        # A short causal prefix next to a much longer CP suffix.
        keep = cols < torch.arange(1, n + 1)[:, None]
        keep[32:] = (cols + torch.arange(n - 32)[:, None]) % context < 2048
        ids = torch.where(keep, cols, context).sort().values[:, :2048]
        ids = ids.masked_fill(ids == context, -1).int()
        k, v = kv.float().chunk(2, dim=-1)
        scores = (q.float() @ k.T / 16).masked_fill(~keep[:, None], -torch.inf)
        expected = scores.softmax(-1) @ v
        ref = torch.autograd.grad(expected, (q, kv), dy.float())
    with _deterministic_training():
        y = sparse_mqa(q, kv, ids)
        short = sparse_mqa(q[:32], kv[:32], ids[:32, :32])
        torch.testing.assert_close(y[:32], short, rtol=0, atol=0)
        grads = torch.autograd.grad(y, (q, kv), dy, retain_graph=True)
        replay = torch.autograd.grad(y, (q, kv), dy)
    for a, b in zip((y, *grads), (expected, *ref), strict=True):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
    for a, b in zip(grads, replay, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("heads", [4, 8])
def test_indexer_ties_and_document_offsets(heads: int) -> None:
    torch.manual_seed(115)
    c = Mistral5Config(hidden_size=256, index_n_heads=heads)
    indexer = Attention(c).cuda().bfloat16().indexer
    indexer.weights_proj.weight.zero_()
    x = torch.randn(53, 256, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(2199, 128, device="cuda", dtype=torch.bfloat16)
    actual = indexer(x, keys, ((9, 9), (44, 2190)))
    assert actual[0, :2].tolist() == [0, -1]
    assert actual[8, :10].tolist() == [*range(9), -1]
    assert torch.equal(
        actual[9:], torch.arange(9, 2057, device=x.device).expand(44, -1)
    )


@pytest.mark.gpu(sm=(100, 103))
def test_sparse_mqa_disjoint_backward() -> None:
    # The second part contains both a long CP suffix and a new document.
    regions = ((1536, 16384), (1024, 32768), (512, 4096))
    torch.manual_seed(192)
    with torch.device("cuda"):
        q = torch.randn(3072, 16, 256, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(53248, 512, dtype=q.dtype, requires_grad=True)
        dy = torch.randn_like(q)
        cols = torch.arange(2048, dtype=torch.int32)[None, :]
        rows = []
        offset = 0
        for nq, nk in regions:
            end = torch.arange(nq, dtype=torch.int32)[:, None] + nk - nq + 1
            ids = offset + cols + (end - 2048).clamp_min(0)
            rows.append(torch.where(cols < end, ids, -1))
            offset += nk
        indices = torch.cat(rows)
        indices[2560:, 128:] = -1

    with _deterministic_training():
        reference = sparse_mqa(q, kv, indices)
        grads = torch.autograd.grad(reference, (q, kv), dy)
        y = sparse_mqa(q, kv, indices, regions=regions)
        got = torch.autograd.grad(y, (q, kv), dy, retain_graph=True)
        replay = torch.autograd.grad(y, (q, kv), dy)
    torch.testing.assert_close(y, reference, atol=0, rtol=0)
    for grad, again, ref in zip(got, replay, grads, strict=True):
        assert torch.equal(grad.view(torch.uint8), again.view(torch.uint8))
        assert (grad.float() - ref.float()).norm() < 0.01 * ref.float().norm()
