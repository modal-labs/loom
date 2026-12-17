"""Packed LoRA gradients across the Qwen4 PLE and QSA boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from loom import LoRAConfig, Parallelism

from .._batch_invariance import check_distributed_packing
from .checkpoint import PRESETS
from .model import Qwen4Moe


def _qwen4(device: torch.device) -> Qwen4Moe:
    torch.manual_seed(305)
    config = PRESETS["qwen4-35b-a3b"].config()
    config.vocab_size, config.eos_token_id, config.pad_token_id = 1024, 91, 0
    config.hidden_size = config.ple_embed_dim = 512
    config.hc_lowrank = 64
    config.ngram_vocab_size_base = 64
    config.linear_num_key_heads, config.linear_num_value_heads = 1, 8
    config.num_attention_heads, config.num_key_value_heads = 8, 1
    config.num_experts, config.num_experts_per_tok = 8, 2
    config.moe_intermediate_size = 256
    config.num_hidden_layers = 3
    config.layer_types = ["linear_attention", "linear_attention", "indexed_attention"]
    # Only the longest target crosses the indexer budget. PLE stays in
    # layer two, so its halo also participates in the backward pass.
    config.indexer_budget = 128
    model = Qwen4Moe.from_config(config)
    for block in model._moe_blocks():
        torch.nn.init.normal_(block.gate.weight, std=0.02)
        torch.nn.init.normal_(block.experts.gate_up_proj, std=0.02)
        torch.nn.init.normal_(block.experts.down_proj, std=0.02)
    model.to(device=device, dtype=torch.bfloat16)
    model.attach_adapters(
        (LoRAConfig(7), LoRAConfig(16), LoRAConfig(8, train_mlp=False))
    )
    for name, param in model.named_parameters():
        if "lora_B" in name or name.endswith("_B"):
            torch.nn.init.normal_(param, std=0.02)
    return model


@pytest.mark.gpu(count=2, dedicated=True, sm_min=100)
@pytest.mark.parametrize("cp", [2, 1])
def test_qwen4_adapter_gradients_ep(tmp_path: Path, cp: int) -> None:
    layout = Parallelism(num_gpus=2, cp=cp, ep=2, fsdp=2)
    check_distributed_packing(tmp_path, layout, _qwen4)
