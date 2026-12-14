from __future__ import annotations

import pytest
import torch

from loom.flops import FlopBatch
from loom.layers.linear import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.layers.mla import MLA
from loom.models import build_model
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import ActivationCheckpointing, TrainingConfig

from ..moe import GatedMLP
from .checkpoint import KimiK2Config
from .model import KimiK2, MoE


def test_kimi_k26_decoder_and_expert_policy() -> None:
    adapter = LoRAConfig(rank=32)
    model = build_model("kimi-k2.6-nvfp4", device="meta", lora_adapters=[adapter])
    assert isinstance(model, KimiK2)
    dense, *routed = model.decoder_layers()
    assert isinstance(dense.mlp, GatedMLP)
    assert len(routed) == 60
    moe = routed[0].mlp
    assert isinstance(moe, MoE)
    assert moe.experts.gate_up_proj.shape == (384, 4096, 7168)
    assert moe.experts.expert_lora is not None
    assert moe.experts.expert_lora.down_A.shape == (384, 32, 2048)
    assert isinstance(moe.shared_experts.up_proj, LoRALinear)
    assert isinstance(dense.self_attn.q_b_proj, LoRALinear)
    assert isinstance(model.lm_head, LoRALinear)
    assert not moe.gate.weight.requires_grad
    assert (
        sum(p.numel() for p in model.parameters() if not p.requires_grad)
        == 1_026_408_232_448
    )
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

    layout = Parallelism(num_gpus=8, cp=8, ep=8, fsdp=8)
    model.configure_training(
        TrainingConfig(
            parallelism=layout,
            activation_checkpointing=ActivationCheckpointing.PREACT_MXFP8,
            expert_grad_rounding="nearest",
        )
    )
    assert (
        dense.mlp.save_preactivation
        == moe.shared_experts.save_preactivation
        == DType.MXFP8
    )
    assert dense.self_attn.save_values
    policies = configure_parameter_numerics(model, parallelism=layout)
    expert = policies["model.layers.1.mlp.experts.gate_up_proj"]
    assert expert.storage == expert.forward == DType.NVFP4
    assert expert.backward == DType.MXFP8 and expert.gradient is None

    def work(*lengths: int) -> int:
        return model.flop_count(FlopBatch(lengths=lengths, lora=adapter)).total

    assert work(8192, 24576) == work(8192) + work(24576) < work(32768)


def test_yarn_mla_matches_deepseek_rotary_and_score_scale() -> None:
    from transformers import DeepseekV3Config
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3Attention,
        DeepseekV3RotaryEmbedding,
    )

    config = DeepseekV3Config(
        max_position_embeddings=262144,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 50000.0,
            "original_max_position_embeddings": 4096,
            "factor": 64.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )
    with torch.device("meta"):
        layer = MLA(KimiK2Config(), 0)
        reference = DeepseekV3Attention(config, 0)
    pos = torch.tensor([[0, 1, 4095, 4096, 8193, 131071, 262143]])
    cos, sin = DeepseekV3RotaryEmbedding(config)(torch.empty(1), pos)
    table = layer._rotary(pos)
    torch.testing.assert_close(table[:, ::2], cos[0, :, :32])
    torch.testing.assert_close(table[:, 1::2], sin[0, :, :32])
    assert layer.scale == pytest.approx(reference.scaling)
