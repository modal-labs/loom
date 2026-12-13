from __future__ import annotations

import pytest

from loom.adapters import set_adapter_layout
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model

from .model import Inkling2


@pytest.mark.parametrize(
    "name,layers,parameters",
    [
        ("inkling-2-mini", 24, 26_068_992),
        ("inkling-2-small", 48, 81_684_480),
    ],
)
def test_text_adapter_layout(name: str, layers: int, parameters: int) -> None:
    model = build_model(name, device="meta", max_lora_rank=32)
    assert isinstance(model, Inkling2)
    assert len(model.decoder_layers()) == layers
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == parameters
    expected = {
        f"model.llm.layers.{i}.attn.{target}"
        for i in range(layers)
        for target in model.lora_attention_targets
    }
    assert set(model.lora_targets) == expected | {"model.llm.unembed"}
    # Reusing an index must reject unsupported expert adapters before changing it.
    config = LoRAConfig(rank=32, train_mlp=False)
    set_adapter_layout(model, (config,))
    with pytest.raises(ValueError, match="train_mlp"):
        set_adapter_layout(model, (LoRAConfig(rank=8),))
    assert model.lora_adapters == (config,)
    # Only the physical layers own factors, even when the core executes repeatedly.
    batch = FlopBatch(lengths=(4, 7), lora=config)
    width = model.backbone.config.hidden_size
    per_layer = (parameters - 32 * (width + model.lm_head.out_features)) // layers
    head = 32 * (width + model.vocab_size)
    assert model.flop_count(batch).backward_weight == 2 * (
        batch.tokens * 48 * per_layer + (batch.tokens - len(batch.lengths)) * head
    )
