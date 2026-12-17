"""Hybrid checkpoint selection and the trainable and published adapter paths."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.qwen3_5.model import Qwen3_5
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.parallelism import Parallelism

from . import qwen
from .model import _initialize_lora, _load, _load_policy, _lora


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
    args = Namespace(
        hf_checkpoint=PRESETS["qwen4-35b-a3b"].checkpoint,
        backend=Namespace(
            world_size=4,
            context_parallel_size=1,
            expert_model_parallel_size=4,
            dp_replicate_size=1,
        ),
        lora_adapter_path=None,
        lora_type="canonical_lora",
        lora_A_init_method="kaiming",
        lora_dropout=0.0,
        lora_rank=32,
        lora_alpha=32,
        experts_shared_outer_loras=False,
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
    model = _load_policy(args, torch.device("meta"), reference=False)
    assert isinstance(model, Qwen3_5Moe)
    assert model.lora_adapters == (LoRAConfig(32),)
    for bank in model.expert_banks():
        assert bank.expert_lora is not None
        assert bank.expert_lora.gate_A.shape == (bank.num_experts, 32, bank.hidden_size)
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


@pytest.mark.parametrize("shared", [True, False])
def test_miles_expert_init_and_packed_gdn_export(shared: bool) -> None:
    miles = pytest.importorskip(
        "miles.backends.training_utils.weight_update.hf_weight_iterator"
    )
    from miles.utils.lora.utils import AdapterSpec
    from transformers import Qwen3_5MoeTextConfig

    from .weights import LoomWeightIterator

    cfg = Qwen3_5MoeTextConfig(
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

    def policy(interval: tuple[int, int] | None) -> Qwen3_5Moe:
        model = Qwen3_5Moe.sparse(cfg, interval)
        model.experts_shared_outer_loras = shared
        model.attach_adapters((LoRAConfig(4),) * 2)
        torch.manual_seed(38)
        _initialize_lora(model, "xavier")
        return model

    full, shard = policy(None), policy((2, 4))
    for bank, local in zip(full.expert_banks(), shard.expert_banks(), strict=True):
        assert bank.expert_lora is not None and local.expert_lora is not None
        for slot in range(2):
            expected = bank.expert_lora.adapter_for_slot(slot)
            actual = local.expert_lora.adapter_for_slot(slot)
            for name in ("gate_A", "up_A", "down_A"):
                global_a = getattr(expected, name)
                local_a = getattr(actual, name)
                if not shared or name == "down_A":
                    global_a = global_a[2:]
                torch.testing.assert_close(global_a, local_a, rtol=0, atol=0)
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
