from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.block_scaled_tensor import BlockScaledTensor

from .checkpoint import KimiK2Config
from .loader import load_weights
from .model import KimiK2, MoE


def test_nvfp4_local_experts_across_shards(tmp_path: Path) -> None:
    c = KimiK2Config(
        hidden_size=256,
        vocab_size=128,
        pad_token_id=127,
        num_hidden_layers=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=256,
        moe_intermediate_size=128,
        q_lora_rank=128,
        kv_lora_rank=128,
        num_attention_heads=2,
    )
    with torch.device("meta"):
        model = KimiK2(c, (2, 4)).bfloat16().requires_grad_(False)
    tensors = {
        f"language_model.{name}": torch.ones(param.shape, dtype=torch.bfloat16)
        for name, param in model.named_parameters()
        if ".experts." not in name
    }
    up = {}
    for e in (2, 3):
        for i, proj in enumerate(("gate", "up", "down")):
            key = f"language_model.model.layers.1.mlp.experts.{e}.{proj}_proj.weight"
            shard = up if proj == "up" else tensors
            n, k = (256, 128) if proj == "down" else (128, 256)
            code = 10 * e + i
            shard[key] = torch.full((n, k // 2), code, dtype=torch.uint8)
            shard[key + "_scale"] = torch.full((n, k // 16), i + 1.0).to(
                torch.float8_e4m3fn
            )
            shard[key + "_scale_2"] = torch.tensor(e + (0.5 if proj == "down" else 0.0))
    save_file(tensors, tmp_path / "main.safetensors")
    save_file(up, tmp_path / "up.safetensors")
    index = dict.fromkeys(tensors, "main.safetensors") | dict.fromkeys(
        up, "up.safetensors"
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    load_weights(model, tmp_path, torch.device("cpu"))
    assert model.lm_head.weight[0, 0] == 1
    mlp = model.decoder_layers()[1].mlp
    assert isinstance(mlp, MoE)
    gate_up, down = mlp.experts.gate_up_proj, mlp.experts.down_proj
    assert isinstance(gate_up, BlockScaledTensor)
    assert isinstance(down, BlockScaledTensor)
    assert gate_up.blocks[:, :4, 0].tolist() == [[20, 21, 20, 21], [30, 31, 30, 31]]
    assert gate_up.scales[0, :4, 0].float().tolist() == [1, 2, 1, 2]
    assert down.blocks[:, 0, 0].tolist() == [22, 32]
    torch.testing.assert_close(gate_up.expert_scales, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(down.expert_scales, torch.tensor([2.5, 3.5]))

    up["language_model.model.layers.1.mlp.experts.3.up_proj.weight_scale_2"].add_(1)
    save_file(up, tmp_path / "up.safetensors")
    with pytest.raises(ValueError, match="weight_scale_2"):
        load_weights(model, tmp_path, torch.device("cpu"))
