"""Hybrid checkpoint selection and the trainable and published adapter paths."""

from __future__ import annotations

import json
from argparse import Namespace
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch

from loom.flops import FlopBatch
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.qwen3_5.model import Qwen3_5
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.parallelism import Parallelism

from . import qwen
from .model import _initialize_lora, _load, _lora

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("qwen3.5-0.8b", "qwen3_5"),
        ("qwen3.5-35b-a3b", "qwen3_5_moe"),
        ("qwen4-35b-a3b", "qwen4_moe"),
    ],
)
def test_hybrid_official_and_local_policy(
    name: str, family: str, tmp_path: Path
) -> None:
    preset = PRESETS[name]
    assert isinstance(preset, qwen.FAMILIES[family])
    text = preset.config().to_dict()
    text["model_type"] = family + "_text"
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": family, "text_config": text})
    )
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    layout = Parallelism(num_gpus=2, cp=2, ep=2 if preset.has_experts else 1)
    for checkpoint in (preset.checkpoint, tmp_path):
        model = _load(checkpoint, torch.device("meta"), layout=layout)
        assert isinstance(model, Qwen3_5)
        assert isinstance(model, Qwen3_5Moe) == preset.has_experts
        assert not any(p.requires_grad for p in model.parameters())
        args = Namespace(
            lora_rank=4,
            lora_alpha=4,
            lora_dropout=0.0,
            lora_type="canonical_lora",
            hf_lora_targets=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "out_proj",
            ],
        )
        model.attach_adapters((_lora(args, model),))
        assert all(
            "in_proj_a" not in path and "in_proj_b" not in path
            for path in model.lora_targets
        )
        args.hf_lora_targets = ["in_proj_qkv", "out_proj"]
        with pytest.raises(ValueError, match="attention LoRA"):
            _lora(args, model)

    # A matching parameter layout alone cannot identify the local decoder.
    text["eos_token_id" if family == "qwen4_moe" else "hidden_act"] = (
        42 if family == "qwen4_moe" else "gelu"
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": family, "text_config": text})
    )
    with pytest.raises(ValueError, match="Qwen"):
        _load(tmp_path, torch.device("meta"), layout=layout)


def test_qwen4_explicit_targets_leave_recurrent_projections_frozen() -> None:
    model = _load(
        PRESETS["qwen4-35b-a3b"].checkpoint,
        torch.device("meta"),
        layout=Parallelism(num_gpus=4, ep=4),
    )
    assert isinstance(model, Qwen3_5Moe)
    args = Namespace(
        lora_rank=32,
        lora_alpha=32,
        experts_shared_outer_loras=True,
        hf_lora_targets=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "gate_up_proj",
            "down_proj",
            "lm_head",
        ],
    )
    config = qwen.lora_config(args, model)
    assert config == LoRAConfig(32)
    model.attach_adapters((config,))
    assert not any(".linear_attn." in name for name in model.lora_targets)

    # With just attention enabled, each trainable matrix contributes one
    # weight-gradient GEMM over all tokens, including the gate half of Q.
    batch = FlopBatch(
        lengths=(77, 43), lora=LoRAConfig(32, train_mlp=False, train_unembed=False)
    )
    weights = sum(
        p.numel()
        for name, p in model.named_parameters()
        if p.requires_grad and ".self_attn." in name
    )
    assert weights > 0
    assert model.flop_count(batch).backward_weight == 2 * batch.tokens * weights


def _sparse_config() -> Qwen3_5MoeTextConfig:
    from transformers import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig(
        hidden_size=32,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )


@pytest.mark.parametrize("method", ["kaiming", "normal", "xavier"])
def test_initialize_lora_redraws_only_shared_expert_factors(method: str) -> None:
    cfg = _sparse_config()
    kaiming = 1 / sqrt(cfg.hidden_size)

    def policy(interval: tuple[int, int] | None, alpha: int) -> Qwen3_5Moe:
        model = Qwen3_5Moe.sparse(cfg, interval)
        torch.manual_seed(38)
        model.attach_adapters((LoRAConfig(4, alpha=alpha),) * 2)
        _initialize_lora(model, method)
        return model

    policies = {alpha: (policy(None, alpha), policy((2, 4), alpha)) for alpha in (4, 8)}
    unscaled = policies[4][0]
    for alpha, (full, shard) in policies.items():
        for name, p in full.named_parameters():
            if not p.requires_grad or name.endswith(".lora_B.weight"):
                continue
            factor = name.rpartition(".")[2]
            local = shard.get_parameter(name)
            if factor in ExpertLoRA.ZERO_FACTORS:
                assert not p.any() and not local.any(), name
                assert len(p) == 4 and len(local) == 2, name
                continue
            # EP shards and alpha / rank see the same draws in the same order.
            assert p.count_nonzero(), name
            torch.testing.assert_close(local, p, atol=0, rtol=0, msg=name)
            scale = alpha / 4 if factor == "down_B" else 1
            drawn = unscaled.get_parameter(name)
            torch.testing.assert_close(p, scale * drawn, atol=0, rtol=0, msg=name)
            if factor in ExpertLoRA.RANDOM_FACTORS:
                peak = drawn.abs().max().item()
                if method == "kaiming":
                    assert peak <= kaiming, name
                elif method == "xavier":
                    assert peak <= sqrt(6 / (p.size(-2) + p.size(-1))), name
                else:
                    assert peak > kaiming, name
    with pytest.raises(ValueError, match="Unknown LoRA A initialization"):
        _initialize_lora(unscaled, "orthogonal")


@pytest.mark.parametrize("method", ["normal", "xavier"])
def test_initialize_lora_respects_dynamic_rank_and_disabled_slots(method: str) -> None:
    from loom import Trainer
    from loom._testing import build_test_gpt_oss

    model = build_test_gpt_oss(max_lora_rank=8, num_adapters=2)
    with Trainer(model) as trainer:
        trainer.add_adapter(LoRAConfig(3, alpha=6), slot=0, seed=7)
        trainer.add_adapter(LoRAConfig(3, train_mlp=False), slot=1, seed=7)
        _initialize_lora(model, method)
    for bank in model.expert_banks():
        assert bank.expert_lora is not None
        active = bank.expert_lora.adapter_for_slot(0)
        disabled = bank.expert_lora.adapter_for_slot(1)
        assert active.gate_A[:3].count_nonzero() and not active.gate_A[3:].any()
        assert active.up_A[:3].count_nonzero() and not active.up_A[3:].any()
        assert active.down_B[:, :3].count_nonzero() and not active.down_B[:, 3:].any()
        for name in ExpertLoRA.ZERO_FACTORS:
            assert not active.get_parameter(name).any(), name
        for name, param in disabled.named_parameters(recurse=False):
            assert not param.any(), name


def test_miles_packed_gdn_export() -> None:
    miles = pytest.importorskip(
        "miles.backends.training_utils.weight_update.hf_weight_iterator"
    )
    from miles.utils.lora.utils import AdapterSpec

    from .weights import LoomWeightIterator

    full = Qwen3_5Moe.sparse(_sparse_config(), None)
    full.attach_adapters((LoRAConfig(4),) * 2)
    torch.manual_seed(38)
    _initialize_lora(full, "xavier")
    iterator = LoomWeightIterator.build(
        Namespace(update_weight_buffer_size=4096),
        full,
        required_placement=miles.WeightUpdatePlacement(gather_pp=True),
        model_name="qwen3_5_moe",
        quantization_config=None,
    )
    prefix = "model.language_model.layers.0.linear_attn.in_proj_"
    source = prefix + "qkv.extra_adapters.0."
    b = full.get_parameter(source + "lora_B.weight")
    torch.nn.init.normal_(b)
    weights = iterator.materialize_adapter(AdapterSpec(slot=1, rank=4, alpha=4))
    for part in "qkv":
        torch.testing.assert_close(
            weights[prefix + part + ".lora_A.weight"],
            full.get_parameter(source + "lora_A.weight").bfloat16(),
        )
    torch.testing.assert_close(
        torch.cat([weights[prefix + part + ".lora_B.weight"] for part in "qkv"]),
        b.bfloat16(),
    )
