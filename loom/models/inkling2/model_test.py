from __future__ import annotations

import pytest
import torch

from loom.adapters import set_adapter_layout
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model

from .checkpoint import PRESETS
from .model import Inkling2


@pytest.mark.parametrize(
    "name,layers,dense_parameters",
    [
        ("inkling-2-mini", 24, 26_068_992),
        ("inkling-2-small", 48, 81_684_480),
    ],
)
def test_text_adapter_layout(name: str, layers: int, dense_parameters: int) -> None:
    model = build_model(name, device="meta", max_lora_rank=32)
    assert isinstance(model, Inkling2)
    assert len(model.decoder_layers()) == layers
    c = model.backbone.config
    width = c.hidden_size
    # Only physical layers own factors, even when the core executes repeatedly.
    per_bank = 3 * 32 * (width + c.n_routed_experts * c.intermediate_size)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == dense_parameters + layers * per_bank
    expected = {
        f"model.llm.layers.{i}.attn.{target}"
        for i in range(layers)
        for target in model.lora_attention_targets
    }
    assert set(model.lora_targets) == expected | {
        "model.llm.unembed",
        "experts.gate_proj",
        "experts.up_proj",
        "experts.down_proj",
    }
    adapter = model.expert_banks()[0].expert_lora
    assert adapter is not None
    config = LoRAConfig(rank=32, train_mlp=False)
    set_adapter_layout(model, (config,))
    assert adapter.rank == 0
    batch = FlopBatch(lengths=(4, 7), lora=config)
    per_layer = (dense_parameters - 32 * (width + model.lm_head.out_features)) // layers
    head = 32 * (width + model.vocab_size)
    assert model.flop_count(batch).backward_weight == 2 * (
        batch.tokens * 48 * per_layer + (batch.tokens - len(batch.lengths)) * head
    )

    # Both presets execute 48 logical layers. Only gate/up A run once per token.
    config = LoRAConfig(rank=8, train_attn=False, train_unembed=False)
    set_adapter_layout(model, (config,))
    assert adapter.rank == 8
    batch = FlopBatch(lengths=(4, 7), lora=config)
    per_token = 8 * (
        2 * width + c.num_experts_per_tok * (3 * c.intermediate_size + width)
    )
    assert model.flop_count(batch).backward_weight == 2 * batch.tokens * 48 * per_token


def test_expert_parallel_adapter_ownership() -> None:
    with torch.device("meta"):
        model = Inkling2(PRESETS["inkling-2-mini"].config, expert_range=(32, 64))
    model.attach_adapters((LoRAConfig(16, train_attn=False, train_unembed=False),))
    bank = model.expert_banks()[0]
    adapter = bank.expert_lora
    assert adapter is not None
    assert adapter.down_A.shape == (32, 16, 1152)
    sharded = set(model.expert_sharded_parameters())
    assert {
        bank.w13_weight,
        bank.w2_weight,
        adapter.gate_B,
        adapter.up_B,
        adapter.down_A,
    } <= sharded
    assert sharded.isdisjoint((adapter.gate_A, adapter.up_A, adapter.down_B))
    assert all(
        ".expert_lora." in name
        for name, p in model.named_parameters()
        if p.requires_grad
    )
