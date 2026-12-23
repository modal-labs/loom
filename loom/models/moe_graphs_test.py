"""Graph replay with external routers, shared experts and packed operands."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import loom
from loom._testing import check_moe_replay
from loom.train import ActivationCheckpointing

from ._testing_batch_invariance import MISTRAL5_CONFIG
from .fp4 import NVFP4ExpertBank
from .kimi_k2.checkpoint import KimiK2Config
from .kimi_k2.model import KimiK2
from .mistral5.model import Mistral5
from .qwen3_5.sparse import Qwen3_5Moe


def _tiny_model(case: str) -> Qwen3_5Moe | KimiK2 | Mistral5:
    if case == "mistral5":
        return Mistral5(replace(MISTRAL5_CONFIG, hybrid_layer_pattern="ME*E"))
    if case == "qwen":
        from transformers import Qwen3_5MoeTextConfig

        config = Qwen3_5MoeTextConfig(
            hidden_size=256,
            vocab_size=128,
            pad_token_id=127,
            num_hidden_layers=1,
            num_experts_per_tok=2,
            layer_types=["full_attention"],
            head_dim=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=128,
        )
        return Qwen3_5Moe.sparse(config, expert_range=None)

    model = KimiK2(
        KimiK2Config(
            hidden_size=256,
            vocab_size=128,
            pad_token_id=127,
            num_hidden_layers=2 if case in ("kimi-layer", "recurrent") else 1,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            n_routed_experts=4,
            moe_intermediate_size=128,
            q_lora_rank=128,
            kv_lora_rank=128,
            num_attention_heads=2,
        )
    )
    if case == "recurrent":
        # The same bank runs twice with different activations.
        model.set_submodule("model.layers.1.mlp.experts", model.expert_banks()[0])
    return model


def test_nvfp4_rounding_survives_operand_reload() -> None:
    pytest.importorskip("quack")
    from loom.kernels.moe.weights.blockscaled import NativeNVFP4Weight

    model = _tiny_model("kimi")
    bank = model.expert_banks()[0]
    assert isinstance(bank, NVFP4ExpertBank)
    bank.prepare_for_fsdp()
    for config, mode in (
        (loom.TrainingConfig(), "dynamic-sr"),
        (loom.TrainingConfig(expert_grad_rounding="nearest"), "dynamic-rne"),
    ):
        model.configure_training(config)
        assert (bank.grad_key is not None) == (mode == "dynamic-sr")
        # Preparing and reloading the packed views works on CPU without a GEMM.
        with patch.object(NativeNVFP4Weight, "_validate"):
            for operand in bank.operands():
                for weight in (operand, operand.for_backward()()):
                    assert isinstance(weight, NativeNVFP4Weight)
                    assert weight.adjoint_mode == mode
                    assert (weight.grad_key is None) == (bank.grad_key is None)


def _worker(rank: int, store: str, case: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    torch.manual_seed(123)
    torch.set_default_dtype(torch.bfloat16)
    model = _tiny_model(case)
    torch.set_default_dtype(torch.float32)
    model.attach_adapters((loom.LoRAConfig(16, train_mlp=case != "recurrent"),))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if isinstance(p, loom.BlockScaledTensor):
                p.blocks.random_(256)
                if p.expert_scales is None:
                    p.scales.fill_(120)
                else:
                    p.scales.fill_(1)
                    # A power-of-two scale would make every FP4 code exact in MXFP8.
                    p.expert_scales.fill_(1.067 / 128)
            elif name.endswith("e_score_correction_bias"):
                p.zero_()
            elif p.ndim >= 2:
                p.normal_(std=0.02)

    config = loom.TrainingConfig(
        parallelism=loom.Parallelism(num_gpus=2, cp=2, ep=2),
        expert_compute=loom.DType.BF16
        if case in ("qwen", "mistral5")
        else loom.DType.NVFP4,
        activation_checkpointing=ActivationCheckpointing.LAYER
        if case == "kimi-layer"
        else ActivationCheckpointing.PREACT_MXFP8,
        microbatch_tokens=2048,
    )
    with loom.Trainer(model.to(device), config) as trainer:
        warmup = torch.randint(128, (1, 2048), device=device)
        trainer.forward_backward(loom.Microbatch(warmup))
        trainer.zero_grad()
        mb = loom.Microbatch(torch.randint(128, (1, 260), device=device), sr_seed=42)
        n = check_moe_replay(trainer, lambda: trainer.forward_backward(mb).loss)
        assert n == (3 if case == "kimi-layer" else 2) * len(model.decoder_layers())
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize(
    "case", ["qwen", "kimi", "kimi-layer", "recurrent", "mistral5"]
)
def test_peer_graphs_match_eager(peer_store: str, case: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store, case), nprocs=2)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    "policy", [ActivationCheckpointing.PREACT_MXFP8, ActivationCheckpointing.LAYER]
)
def test_local_qwen_lora_replay(policy: ActivationCheckpointing) -> None:
    """Bias-free experts fuse the down residual or the entire local MLP."""
    torch.manual_seed(123)
    device = torch.device("cuda", torch.cuda.current_device())
    model = _tiny_model("qwen").to(device=device, dtype=torch.bfloat16)
    model.attach_adapters((loom.LoRAConfig(12),))
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.02)

    config = loom.TrainingConfig(
        microbatch_tokens=1024, activation_checkpointing=policy
    )
    with loom.Trainer(model, config) as trainer:
        trainer.forward_backward(
            loom.Microbatch(torch.randint(128, (1, 512), device=device))
        )
        trainer.zero_grad()
        batch = loom.Microbatch(torch.randint(128, (1, 131), device=device), sr_seed=42)
        check_moe_replay(trainer, lambda: trainer.forward_backward(batch).logprobs)
