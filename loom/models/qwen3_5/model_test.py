from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from loom.flops import FlopBatch
from loom.layers.gated_delta import GatedDeltaNet
from loom.layers.lora_config import LoRAConfig
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.train import ActivationCheckpointing, TrainingConfig

from .loader import load_weights
from .mlp import MLP
from .model import Qwen3_5
from .sparse import Qwen3_5Moe


def test_hybrid_checkpoint_and_adapters(tmp_path: Path) -> None:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        head_dim=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    state = Qwen3_5TextModel(config).bfloat16().state_dict()
    state["layers.0.linear_attn.A_log"] = state["layers.0.linear_attn.A_log"].float()
    tensors = {f"model.language_model.{k}": v for k, v in state.items()}
    tensors["model.visual.ignore"] = torch.zeros(1)
    name = "model-00001-of-00001.safetensors"
    save_file(tensors, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, name)})
    )
    with torch.device("meta"):
        model = Qwen3_5(config).bfloat16()
    load_weights(model, tmp_path, torch.device("cpu"))
    assert model.lm_head.weight is model.backbone.embed_tokens.weight
    torch.testing.assert_close(model.backbone.state_dict(), state, equal_nan=True)
    assert not any(p.requires_grad for p in model.parameters())

    adapter = LoRAConfig(12)
    model.attach_adapters((adapter,))
    model.configure_training(
        TrainingConfig(activation_checkpointing=ActivationCheckpointing.PREACT_MXFP8)
    )
    recurrent, attention = model.decoder_layers()
    assert isinstance(recurrent.linear_attn, GatedDeltaNet) and isinstance(
        attention.mlp, MLP
    )
    assert recurrent.linear_attn.recompute_gate
    assert attention.mlp.save_preactivation is DType.MXFP8
    assert len(model.lora_targets) == 5 + 4 + 2 * 3 + 1
    total = model.flop_count(FlopBatch(lengths=(120,), lora=adapter))
    packed = model.flop_count(FlopBatch(lengths=(60, 60), lora=adapter))
    assert total.backward_weight > 0 and total.forward > packed.forward
    model.configure_training(
        TrainingConfig(activation_checkpointing=ActivationCheckpointing.LAYER)
    )
    assert model.backbone.checkpointing and not recurrent.linear_attn.recompute_gate
    assert attention.mlp.save_preactivation is None


def test_full_finetuning_owns_the_entire_decoder() -> None:
    from loom.models import build_model

    for name in ("qwen3.5-4b", "qwen3.5-35b-a3b"):
        model = build_model(name, device="meta", weights="pretrained", lora_rank=0)
        assert isinstance(model, Qwen3_5)
        assert all(p.requires_grad for p in model.parameters())
        model.attach_adapters((LoRAConfig(rank=16),))
        for key, param in model.named_parameters():
            assert param.requires_grad == ("lora" in key), key


def test_sparse_qwen_expert_parallel_training() -> None:
    from loom.models import build_model

    layout = Parallelism(num_gpus=2, ep=2)
    config = TrainingConfig(
        parallelism=layout,
        activation_checkpointing=ActivationCheckpointing.PREACT_MXFP8,
    )
    for name in ("qwen3.5-35b-a3b", "qwen4-35b-a3b"):
        model = build_model(name, device="meta", parallelism=layout, lora_rank=16)
        assert isinstance(model, Qwen3_5Moe)
        model.configure_training(config)
        block = model._moe_blocks()[0]
        assert block.experts.expert_lora is not None
        assert block.shared_expert.save_preactivation is DType.MXFP8
        assert any(
            isinstance(m, GatedDeltaNet) and m.recompute_gate for m in model.modules()
        )
