from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom.engine import PackedDocuments, _deterministic_training
from loom.flops import FlopBatch
from loom.kernels.attention.cp_layout import document_zigzag_spans
from loom.layers.linear import LoRALinear
from loom.parallelism import ContextShard

from .checkpoint import Mistral5Config
from .gdp import GatedDeltaProduct, gdp_flops


def test_gdp_flops() -> None:
    c = Mistral5Config()
    with torch.device("meta"):
        layer = GatedDeltaProduct(c)
    batch = FlopBatch(lengths=(32, 65), forward_only=True)
    # Every projection and convolution weight participates once per token.
    weights = sum(p.numel() for p in layer.parameters() if p.ndim == 2)
    recurrence = (2 * 3 + 1) * 24 * 128 * 64
    work = gdp_flops(batch, c, input_grad=False, rank=0)
    assert work.total == work.forward == 2 * batch.tokens * (weights + recurrence)


def test_reference_packed_replay() -> None:
    torch.manual_seed(812)
    config = Mistral5Config(
        hidden_size=32,
        gdp_heads=2,
        gdp_key_dim=8,
        gdp_value_dim=4,
        decay_lower_bound=-0.25,
    )
    layer = GatedDeltaProduct(config)
    docs = (3, 9)
    packed = PackedDocuments.from_lengths(docs, "cpu")
    x = torch.randn(1, sum(docs), 32, requires_grad=True)
    dy = torch.randn_like(x)
    y = layer(x, packed=packed)
    solo = layer(x[:, -docs[-1] :])
    torch.testing.assert_close(y[:, -docs[-1] :], solo)
    inputs = (x, *layer.parameters())
    grads = torch.autograd.grad(y, inputs, dy)
    layer.recompute_gate = True
    replay = layer(x, packed=packed)
    replay_grads = torch.autograd.grad(replay, inputs, dy)
    torch.testing.assert_close((y, grads), (replay, replay_grads), rtol=0, atol=0)


def _compare(group: dist.ProcessGroup | None) -> None:
    torch.manual_seed(812)
    config = Mistral5Config(
        hidden_size=128, gdp_heads=2, decay_lower_bound=-20.0 if group else None
    )
    layer = GatedDeltaProduct(config).requires_grad_(False)
    layer.decay.A_log.fill_(-4)
    if group is not None:
        layer.decay.A_log[0] = 4
    layer.o_norm.weight.uniform_(0.5, 1.5)
    for name in ("wq", "wk", "wv", "wo_gate", "wo"):
        adapter = LoRALinear(getattr(layer, name), rank=16)
        torch.nn.init.normal_(adapter.lora_B.weight, std=0.02)
        setattr(layer, name, adapter)
    layer.bfloat16()
    ref = deepcopy(layer).float()
    layer.cuda()
    # Include a shard shorter than the convolution halo and a CP cut
    # between recurrent chunks so both exchanges run in both directions.
    docs = (4, 128, 132)
    x = torch.randn(1, sum(docs), 128, dtype=torch.bfloat16).float().requires_grad_()
    dy = torch.randn_like(x).bfloat16()
    expected = ref(x, packed=PackedDocuments.from_lengths(docs, "cpu"))
    expected.backward(dy.float())
    size, rank = (group.size(), group.rank()) if group else (1, 0)

    def inputs(
        docs: tuple[int, ...],
    ) -> tuple[Tensor, PackedDocuments | None, ContextShard | None]:
        packed = PackedDocuments.from_lengths(docs, "cuda")
        spans = document_zigzag_spans(docs, size, rank)
        owned = torch.cat([torch.arange(i, j) for i, j in spans])
        if group is None:
            return owned, packed, None
        shard = ContextShard(
            group, packed.position_ids[:, owned], packed, spans[0][0], sum(docs)
        )
        return owned, None, shard

    owned, packed, shard = inputs(docs)
    local = x[:, owned].detach().to("cuda", torch.bfloat16).requires_grad_()
    seed = dy[:, owned].cuda()
    trainable = [(name, p) for name, p in layer.named_parameters() if p.requires_grad]
    with _deterministic_training():

        def evaluate() -> tuple[Tensor, ...]:
            y = layer(local, packed=packed, context_parallel=shard)
            return y, *torch.autograd.grad(y, (local, *(p for _, p in trainable)), seed)

        got = evaluate()
        layer.recompute_gate = True
        torch.testing.assert_close(evaluate(), got, rtol=0, atol=0)
        with torch.inference_mode():
            _, single, cp = inputs((docs[-1],))
            last = slice(-docs[-1] // size, None)
            solo = layer(local[:, last], packed=single, context_parallel=cp)
            torch.testing.assert_close(got[0][:, last], solo, rtol=0, atol=0)

    assert x.grad is not None
    want = [expected[:, owned], x.grad[:, owned]]
    for (name, _), gradient in zip(trainable, got[2:], strict=True):
        if group is not None:
            dist.all_reduce(gradient, group=group)
        grad = ref.get_parameter(name).grad
        assert grad is not None
        want.append(grad)
    names = ("output", "input", *(name for name, _ in trainable))
    for name, actual, target in zip(names, got, want, strict=True):
        rel = (actual.detach().float().cpu() - target).norm() / target.norm()
        assert rel < 0.05, f"{name} relative L2 {rel.item()}"


@pytest.mark.gpu(sm_min=90)
def test_packed_gdp() -> None:
    _compare(None)


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        assert dist.group.WORLD is not None
        _compare(dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_gdp_context_parallel(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
