"""Expert packing and routing must preserve the Hugging Face checkpoint function."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .moe import Experts, SparseMoE


def test_qwen_sparse_checkpoint_and_gradients(tmp_path: Path) -> None:
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeSparseMoeBlock,
    )

    torch.manual_seed(12)
    config = Qwen3_5MoeTextConfig(
        hidden_size=24,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=11,
        shared_expert_intermediate_size=13,
    )
    config._experts_implementation = "eager"
    reference = Qwen3_5MoeSparseMoeBlock(config).requires_grad_(False)
    for param in reference.parameters():
        param.normal_(std=0.16)
    path = tmp_path / "experts.safetensors"
    save_file(reference.experts.state_dict(), path)
    layer = SparseMoE(config)
    with torch.device("meta"):
        shard = Experts(config, expert_range=(2, 4))
    with safe_open(path, framework="pt") as reader:
        for name in reader.keys():
            for bank in (layer.experts, shard):
                bank.load_projection(
                    name, reader.get_slice(name), device=torch.device("cpu")
                )
            torch.testing.assert_close(
                getattr(shard, name), getattr(layer.experts, name)[2:]
            )
    for name in ("gate", "shared_expert", "shared_expert_gate"):
        getattr(layer, name).load_state_dict(getattr(reference, name).state_dict())

    reference.requires_grad_(True)
    layer.requires_grad_(True)
    x = torch.randn(2, 7, config.hidden_size, requires_grad=True)
    expected, actual = reference(x), layer(x)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(x)
    names = list(dict(reference.named_parameters()))
    want = torch.autograd.grad(expected, (x, *reference.parameters()), dy)
    got = torch.autograd.grad(actual, (x, *(layer.get_parameter(k) for k in names)), dy)
    for key, target, grad in zip(["input", *names], want, got, strict=True):
        if key == "experts.gate_up_proj":
            target = target.unflatten(1, (2, -1)).transpose(1, 2).flatten(1, 2)
        torch.testing.assert_close(grad, target, msg=lambda msg: f"{key}: {msg}")


@pytest.mark.parametrize("shared_outer", [True, False])
def test_shared_and_routed_adapters_round_trip(
    tmp_path: Path, shared_outer: bool
) -> None:
    from transformers import Qwen3_5MoeTextConfig

    from loom.checkpoint import load_adapter, save_adapter
    from loom.layers.linear import LoRALinear
    from loom.layers.lora_config import LoRAConfig

    from .sparse import Qwen3_5Moe

    config = Qwen3_5MoeTextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    model = Qwen3_5Moe.sparse(config, expert_range=None)
    model.base_model_name_or_path = "Qwen/Qwen3.5-35B-A3B"
    model.experts_shared_outer_loras = shared_outer
    model.attach_adapters(
        (
            LoRAConfig(3, train_attn=False, train_unembed=False),
            LoRAConfig(5, train_mlp=False),
        )
    )
    bank = model.expert_banks()[0].expert_lora
    assert bank is not None and bank.adapter_for_slot(1).rank == 0
    sharded = set(model.expert_sharded_parameters())
    for slot, rank in enumerate((3, 0)):
        adapter = bank.adapter_for_slot(slot)
        outer = () if shared_outer else (config.num_experts,)
        assert (
            adapter.gate_A.shape
            == adapter.up_A.shape
            == (*outer, rank, config.hidden_size)
        )
        assert adapter.down_B.shape == (*outer, config.hidden_size, rank)
        for weight in adapter.parameters(recurse=False):
            assert (weight in sharded) == (weight.ndim == 3)
    mlp = model.get_submodule("model.language_model.layers.0.mlp")
    gate = mlp.get_submodule("shared_expert.gate_proj")
    assert isinstance(gate, LoRALinear) and gate.adapter_for_slot(1).rank == 0
    trainable = [param for param in mlp.parameters() if param.requires_grad]
    assert len(trainable) == 12
    with torch.no_grad():
        for param in trainable:
            param.normal_()
        save_adapter(model, tmp_path)
        saved = [param.clone() for param in trainable]
        for param in trainable:
            param.zero_()
        load_adapter(model, tmp_path)
    torch.testing.assert_close(trainable, saved)
