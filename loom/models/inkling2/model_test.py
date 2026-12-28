from __future__ import annotations

import pytest

from loom.adapters import set_adapter_layout
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model

from .model import Inkling2


@pytest.mark.parametrize(
    "name,layers,dense_parameters",
    [
        ("inkling-2-mini", 24, 26_068_992),
        ("inkling-2-mini-base", 24, 26_068_992),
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
    metrics = model.expert_precision(pretrained=True)
    assert metrics["expert_adapter_parameters"] == layers * per_bank
    assert metrics["resident_dtype"] == ("nvfp4", "mxfp8")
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
