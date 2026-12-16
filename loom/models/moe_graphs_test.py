"""Peer MoE graph replay with external routers and shared experts."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom import (
    BlockScaledTensor,
    DType,
    LoRAConfig,
    Microbatch,
    Parallelism,
    Trainer,
    TrainingConfig,
)
from loom.train import ActivationCheckpointing

from .kimi_k2.checkpoint import KimiK2Config
from .kimi_k2.model import KimiK2
from .qwen3_5.sparse import Qwen3_5Moe


def _tiny_model(compute: DType) -> Qwen3_5Moe | KimiK2:
    if compute == DType.NVFP4:
        return KimiK2(
            KimiK2Config(
                hidden_size=256,
                vocab_size=128,
                pad_token_id=127,
                num_hidden_layers=1,
                first_k_dense_replace=0,
                n_routed_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=128,
                q_lora_rank=128,
                kv_lora_rank=128,
                num_attention_heads=2,
            )
        )

    from transformers import Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        hidden_size=256,
        vocab_size=128,
        pad_token_id=127,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    return Qwen3_5Moe.sparse(config, expert_range=None)


@torch.no_grad()
def _random_model(compute: DType) -> Qwen3_5Moe | KimiK2:
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = _tiny_model(compute)
    finally:
        torch.set_default_dtype(previous)
    model.attach_adapters((LoRAConfig(16),))
    for name, p in model.named_parameters():
        if isinstance(p, BlockScaledTensor):
            assert p.expert_scales is not None
            p.blocks.random_(256)
            p.scales.fill_(1)
            p.expert_scales.fill_(1 / 128)
        elif name.endswith("e_score_correction_bias"):
            p.zero_()
        elif p.ndim >= 2:
            p.normal_(std=0.02)
    return model


def _worker(rank: int, store: str, compute: DType) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    torch.manual_seed(123)
    model = _random_model(compute).to(device)
    batches = [
        Microbatch(torch.randint(model.vocab_size, (1, n), device=device))
        for n in (2048, 260)
    ]
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, ep=2),
        ep_backend="peer",
        expert_compute=compute,
        activation_checkpointing=ActivationCheckpointing.PREACT_MXFP8,
        microbatch_tokens=2048,
        moe_cuda_graphs=True,
        moe_cuda_graph_max_tokens=1024,
        expert_grad_rounding="nearest",
    )
    with Trainer(model, config) as trainer:
        # The first training call discovers the routed operands and captures.
        trainer.forward_backward(batches[0])
        trainer.zero_grad()
        graphs = model._moe_graphs
        assert graphs is not None and list(graphs.buckets) == [1024]
        rng = model.rounding_rng
        cursor = rng.state_dict() if rng is not None else None
        (bank,) = model.expert_banks()

        def step() -> dict[str, Tensor]:
            scores: list[Tensor] = []

            def skew_routes(
                module: nn.Module, args: tuple[Tensor, ...]
            ) -> tuple[Tensor, ...]:
                # Both routers pass (states, expert IDs, scores) to the bank.
                args[2].retain_grad()
                scores.append(args[2])
                return (
                    args[0],
                    torch.arange(args[1].size(-1), device=device, dtype=args[1].dtype)
                    .expand_as(args[1])
                    .contiguous(),
                    args[2],
                )

            result = {}
            outputs: list[Tensor] = []

            def retain_output(
                module: nn.Module, args: tuple[Tensor, ...], value: Tensor
            ) -> None:
                outputs.append(value.detach().clone())

            with (
                bank.register_forward_pre_hook(skew_routes),
                bank.register_forward_hook(retain_output),
            ):
                for i, batch in enumerate(batches):
                    result[f"loss_{i}"] = trainer.forward_backward(batch)["loss_sum"]
                    result[f"output_{i}"] = outputs.pop()
                    grad = scores.pop().grad
                    assert grad is not None and grad.any()
                    result[f"scores_{i}"] = grad.clone()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, name
                    result[name] = p.grad.clone()
            return result

        model._moe_graphs = None
        expected = step()
        trainer.zero_grad()
        if rng is not None:
            assert cursor is not None
            rng.load_state_dict(cursor)
        model._moe_graphs = graphs
        actual = step()
        assert graphs.live is not None and graphs.live.item() == 130
        for name, tensor in expected.items():
            torch.testing.assert_close(
                tensor, actual[name], rtol=0.05, atol=5e-4, msg=name
            )
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize("compute", (DType.BF16, DType.NVFP4), ids=("qwen", "kimi"))
def test_peer_graphs_match_eager(peer_store: str, compute: DType) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store, compute), nprocs=2)


def _recurrent_worker(rank: int, store: str) -> None:
    from loom.engine import _deterministic_training
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.adapter_routing import ExpertBatch, use_expert_batch
    from loom.layers.moe_graphs import MoEGraphs
    from loom.parallelism import ExpertParallel

    from .inkling2.checkpoint import Inkling2Config
    from .inkling2.moe import MoE

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    torch.manual_seed(123 + rank)
    group = dist.group.WORLD
    assert group is not None
    ep = ExpertParallel(group, None)
    cfg = Inkling2Config(
        hidden_size=256,
        num_attention_heads=4,
        intermediate_size=128,
        num_hidden_layers=6,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    rng = SeedGenerator(42 + rank, device)
    plan = None
    blocks = []
    for idx in (0, 5):
        mlp = MoE(cfg, idx, expert_range=(2 * rank, 2 * rank + 2)).to(device)
        mlp.gate.weight.normal_(std=0.025)
        for weight in (mlp.experts.w13_weight, mlp.experts.w2_weight):
            if weight.expert_scales is not None:
                weight.blocks.random_(256)
                weight.scales.fill_(1)
                weight.expert_scales.fill_(1 / 256)
            else:
                weight.blocks.copy_(torch.randn(weight.blocks.shape, device=device))
                weight.scales.fill_(121)
        plan = mlp.prepare(
            ep,
            peer_tokens=1024,
            plan=plan,
            save_preactivation=DType.MXFP8,
            grad_rng=rng,
        )
        blocks.append(mlp)
    assert plan is not None
    graphs = MoEGraphs(1024)

    def run(x: Tensor, dy: Tensor) -> tuple[Tensor, Tensor]:
        # One frozen NVFP4 layer executes twice before the MXFP8 layer.
        out = blocks[1](blocks[0](blocks[0](x)))
        return out.detach(), torch.autograd.grad(out, x, dy)[0]

    with _deterministic_training():
        for n in (1024, 270, 1024):
            x = torch.randn(
                n, 256, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            dy = torch.randn_like(x)
            cursor = rng.state_dict()
            # Model.forward supplies the live extent to placement even in eager.
            with use_expert_batch(ExpertBatch(group, n, (0,))):
                reference = run(x, dy)
            rng.load_state_dict(cursor)
            batch = ExpertBatch(group, n, (0,), replay=graphs)
            with graphs.activate(n), use_expert_batch(batch):
                actual = run(x, dy)
            assert len(graphs.buckets[1024]) == 3
            assert rng.state_dict()["block_offset"] > cursor["block_offset"]
            for a, b in zip(actual, reference, strict=True):
                torch.testing.assert_close(a, b, rtol=0.1, atol=5e-3)
    graphs.close()
    plan.close()
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_repeated_frozen_experts(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_recurrent_worker, args=(peer_store,), nprocs=2)
