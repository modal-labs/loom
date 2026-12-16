"""MoE-only replay across token counts, using a small two-layer GPT-OSS."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, small_gpt_oss_config
from loom.train import ActivationCheckpointing

from .moe_graphs import _same_operand, graph_capacity


def test_graph_capacities() -> None:
    assert [graph_capacity(n, 2050) for n in (1, 1024, 1025, 2048, 2050)] == [
        1024,
        1024,
        2048,
        2048,
        2050,
    ]
    assert TrainingConfig().moe_cuda_graph_max_tokens == 16384
    with pytest.raises(ValueError, match="nonnegative"):
        TrainingConfig(moe_cuda_graph_max_tokens=-1)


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


def test_graph_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    model = build_test_gpt_oss(lora_rank=8)
    model.peer_tokens_per_rank = 32768
    config = TrainingConfig(parallelism=Parallelism(num_gpus=2, cp=2, ep=2))
    trainer = Trainer(model, config)
    monkeypatch.setattr("loom.train.training_gpu_family", lambda _: "blackwell")
    assert trainer.moe_cuda_graph_max_tokens == 0
    trainer.ep_backend = "peer"
    assert trainer.moe_cuda_graph_max_tokens == 16384
    with monkeypatch.context() as patch:
        patch.setattr(model, "_moe_graphs", SimpleNamespace(max_tokens=8192))
        assert trainer.moe_cuda_graph_max_tokens == 8192
    for limit in (0, 1800, 32768, 65536):
        trainer.config = replace(config, moe_cuda_graph_max_tokens=limit)
        assert trainer.moe_cuda_graph_max_tokens == min(limit, 32768)
    trainer.config = replace(
        config, activation_checkpointing=ActivationCheckpointing.LAYER
    )
    assert trainer.moe_cuda_graph_max_tokens == 0
    trainer.config = config
    trainer.forward_fn = lambda m, batch: m(batch)
    assert trainer.moe_cuda_graph_max_tokens == 0
    trainer.forward_fn = None
    monkeypatch.setattr("loom.train.training_gpu_family", lambda _: "hopper")
    assert trainer.moe_cuda_graph_max_tokens == 0


@pytest.mark.parametrize(
    "adapters",
    [dict(lora_rank=8, num_adapters=2), dict(max_lora_rank=8), dict(lora_rank=0)],
)
def test_variable_adapters_and_full_training_stay_eager(
    adapters: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("loom.train.training_gpu_family", lambda _: "blackwell")
    model = build_test_gpt_oss(**adapters)
    model.peer_tokens_per_rank = 1024
    trainer = Trainer(
        model, TrainingConfig(parallelism=Parallelism(num_gpus=2, cp=2, ep=2))
    )
    trainer.ep_backend = "peer"
    assert trainer.moe_cuda_graph_max_tokens == 0


def _worker(rank: int, store: str) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed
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
    model = GptOss(cfg, device=device, dtype=torch.bfloat16).train()
    for block in model.decoder_layers():
        block.mlp.experts = make_packed(cfg).to(device)
    # A rank not divisible by eight also tests padding the peer factors.
    model.attach_adapters((LoRAConfig(12),))
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.01)
    # Two buckets and eager fallback in one accumulated update.
    batches = [
        Microbatch(torch.randint(cfg.vocab_size, shape, device=device))
        for shape in ((1, 2048), (2, 1032), (1, 2080), (1, 260))
    ]
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, ep=2),
        ep_backend="peer",
        expert_compute=DType.MXFP4,
        microbatch_tokens=2080,
        moe_cuda_graph_max_tokens=1032,
    )
    with Trainer(model, config) as trainer:
        params = [p for p in model.parameters() if p.requires_grad]
        graphs = model._moe_graphs
        rng = model.rounding_rng
        assert graphs is not None and rng is not None
        assert trainer.moe_cuda_graph_max_tokens == 1032
        assert not graphs.buckets
        assert rng.state_dict()["block_offset"] == 0
        trainer.forward_backward(batches[2])
        trainer.zero_grad()
        assert not graphs.buckets
        rng.reserve(17)
        cursor = rng.state_dict()
        state = TrainingState(model, trainer.optimizer)
        saved = state.state_dict()
        rng.reserve(35)
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        trainer.forward_backward(batches[0])
        assert torch.equal(torch.get_rng_state(), cpu_rng)
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
        trainer.zero_grad()
        assert sorted(graphs.buckets) == [1024, 1032]
        state.load_state_dict(saved)
        assert not graphs.buckets and rng.state_dict() == cursor
        trainer.forward(batches[0])
        assert all(p.grad is None for p in params)

        def reject(output: torch.Tensor, batch: dict) -> torch.Tensor:
            raise ValueError("rejected loss")

        with pytest.raises(ValueError, match="rejected loss"):
            trainer.forward_backward(batches[0], reject)
        assert graphs.tokens is None and not graphs.buckets
        trainer.forward_backward(batches[0])
        trainer.zero_grad()
        assert sorted(graphs.buckets) == [1024, 1032]
        # A larger workspace replaces all peer pointers, even for small batches.
        original = graphs.plan
        model.reserve_peer_workspace(1100)
        assert original is not None and not original.uses_peer
        trainer.forward_backward(batches[0])
        trainer.zero_grad()
        assert graphs.plan is not original and sorted(graphs.buckets) == [1024, 1032]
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
