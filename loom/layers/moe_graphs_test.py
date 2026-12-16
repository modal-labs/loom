"""MoE-only replay across token counts, using a small two-layer GPT-OSS."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, small_gpt_oss_config

from .moe_graphs import _same_operand, graph_capacity, validate_graph_config


def test_graph_capacities() -> None:
    assert [graph_capacity(n) for n in (1, 1024, 1025, 16384, 16385)] == [
        1024,
        1024,
        2048,
        16384,
        16385,
    ]


def test_frozen_operand_identity() -> None:
    from loom.models.gpt_oss.packed_test import make_packed

    # Both transposes and packed BF16 loaders are recreated on every forward.
    weight = torch.empty(4, 32, 64)
    assert _same_operand(weight.mT, weight.mT)
    assert not _same_operand(weight.mT, weight.clone().mT)
    assert not _same_operand(weight[:2], weight[2:])
    cfg = small_gpt_oss_config()
    bank = make_packed(cfg)
    gate, down = bank.native_projections()
    assert _same_operand(gate, bank.native_projections()[0])
    assert not _same_operand(gate, down)
    assert not _same_operand(gate, make_packed(cfg).native_projections()[0])


@pytest.mark.parametrize(
    "adapters", [dict(lora_rank=8, num_adapters=2), dict(max_lora_rank=8)]
)
def test_graphs_reject_variable_adapters(adapters: dict[str, int]) -> None:
    model = build_test_gpt_oss(eager=True, **adapters)
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, ep=2),
        expert_compute=DType.MXFP4,
        moe_cuda_graphs=True,
    )
    with pytest.raises(ValueError, match="one fixed LoRA"):
        validate_graph_config(model, config)


def _worker(rank: int, store: str) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed
    from loom.models.transformers import random_hf_model
    from loom.training_state import TrainingState

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    torch.manual_seed(123)
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(random_hf_model(cfg, device, torch.bfloat16)).train()
    for block in model.decoder_layers():
        block.mlp.experts = make_packed(cfg).to(device)
    # A rank not divisible by eight also tests padding the peer factors.
    model.attach_adapters((LoRAConfig(12),))
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.01)
    # CP2 gives two buckets. Exercise both directions and repeat the first
    # one with a shorter prefix, including a multi-row microbatch.
    batches = [
        Microbatch(torch.randint(cfg.vocab_size, shape, device=device))
        for shape in ((1, 2048), (2, 1032), (1, 260))
    ]
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, ep=2),
        ep_backend="peer",
        expert_compute=DType.MXFP4,
        microbatch_tokens=2064,
        moe_cuda_graphs=True,
    )
    with Trainer(model, config) as trainer:
        params = [p for p in model.parameters() if p.requires_grad]
        graphs = model._moe_graphs
        rng = model.rounding_rng
        assert graphs is not None and rng is not None
        assert not graphs.buckets
        assert rng.state_dict()["block_offset"] == 0
        rng.reserve(17)
        cursor = rng.state_dict()
        state = TrainingState(model, trainer.optimizer)
        saved = state.state_dict()
        rng.reserve(35)
        trainer.forward_backward(batches[0])
        trainer.zero_grad()
        assert sorted(graphs.buckets) == [1024, 2048]
        state.load_state_dict(saved)
        assert not graphs.buckets and rng.state_dict() == cursor
        trainer.forward(batches[0])
        assert all(p.grad is None for p in params)

        def reject(output: torch.Tensor, batch: dict) -> torch.Tensor:
            raise ValueError("rejected loss")

        with pytest.raises(ValueError, match="rejected loss"):
            trainer.forward_backward(batches[0], reject)
        assert not graphs.pending and not graphs.buckets
        trainer.forward_backward(batches[0])
        trainer.zero_grad()
        assert sorted(graphs.buckets) == [1024, 2048]
        cursor = rng.state_dict()

        def step() -> tuple[list[torch.Tensor], dict[str, int]]:
            losses = [trainer.forward_backward(b)["loss_sum"] for b in batches]
            return losses + [
                p.grad.clone() for p in params if p.grad is not None
            ], rng.state_dict()

        model._moe_graphs = None
        eager, expected = step()
        trainer.zero_grad()
        rng.load_state_dict(cursor)
        model._moe_graphs = graphs
        replayed, actual = step()
        assert graphs.live.item() == 130
        assert expected == actual
        assert len(eager) == len(params) + len(batches)
        for x, y in zip(eager, replayed, strict=True):
            assert torch.equal(
                x.flatten().view(torch.uint8), y.flatten().view(torch.uint8)
            )
    assert model._moe_graphs is None
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_graphs_match_eager_with_accumulation(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)
