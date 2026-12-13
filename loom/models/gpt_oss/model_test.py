from __future__ import annotations

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.models.gpt_oss import GptOss


@pytest.mark.parametrize(
    "name,layers,experts,parameters",
    [
        ("gpt-oss-20b", 24, 32, 20_914_757_184),
        ("gpt-oss-120b", 36, 128, 116_829_156_672),
    ],
)
def test_gpt_oss_dimensions_without_allocating_weights(
    name: str,
    layers: int,
    experts: int,
    parameters: int,
) -> None:
    pytest.importorskip("transformers")
    model = build_model(name, device="meta", dtype=torch.bfloat16)
    assert isinstance(model, GptOss)
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert all(
        p.dtype == torch.bfloat16 and p.device.type == "meta"
        for p in model.parameters()
    )
    config = model.backbone.config
    assert len(model.backbone.layers) == layers
    assert (config.num_local_experts, config.num_experts_per_tok) == (experts, 4)
    assert config.layer_types == ["sliding_attention", "full_attention"] * (layers // 2)
    assert config.sliding_window == 128


def test_20b_rank_64_adapter_counts_and_frozen_base() -> None:
    pytest.importorskip("transformers")
    model = build_model(
        "gpt-oss-20b",
        device="meta",
        dtype=torch.bfloat16,
        lora_adapters=[LoRAConfig(64, train_unembed=False)],
    )
    trainables = {name: p for name, p in model.named_parameters() if p.requires_grad}
    expert = sum(p.numel() for n, p in trainables.items() if ".expert_lora." in n)
    attention = sum(p.numel() for n, p in trainables.items() if ".self_attn." in n)
    assert (expert, attention) == (437_944_320, 31_850_496)
    assert sum(p.numel() for p in trainables.values()) == 469_794_816
    assert all(p.dtype == torch.float32 for p in trainables.values())


def test_lora_base_keys_and_gradients_match_merged_reference() -> None:
    transformers = pytest.importorskip("transformers")
    from loom.layers import LoRALinear

    torch.manual_seed(11)
    adapted = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)]
    )
    stock = transformers.AutoModelForCausalLM.from_config(
        adapted.backbone.config, attn_implementation="eager"
    )
    original = stock.state_dict()
    keys = set(adapted.state_dict())
    adapters = {k for k in keys if ".lora_A.weight" in k or ".lora_B.weight" in k}
    assert keys - adapters == set(original)
    mismatch = adapted.load_state_dict(original, strict=False)
    assert set(mismatch.missing_keys) == adapters
    assert not mismatch.unexpected_keys
    for name, tensor in original.items():
        torch.testing.assert_close(adapted.state_dict()[name], tensor, rtol=0, atol=0)

    layers = [(k, v) for k, v in adapted.named_modules() if isinstance(v, LoRALinear)]
    with torch.no_grad():
        for name, layer in layers:
            layer.lora_B.weight.normal_(std=0.01)
            combined = layer.lora_B.weight @ layer.lora_A.weight
            stock.get_parameter(f"{name}.weight").add_(combined)
    ids = torch.tensor([[5, 8, 1, 29], [9, 3, 11, 2]])
    actual = adapted(ids)
    expected = stock(ids).logits
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, layer in layers:
        grad = stock.get_parameter(f"{name}.weight").grad
        torch.testing.assert_close(
            layer.lora_A.weight.grad, layer.lora_B.weight.T @ grad
        )
        torch.testing.assert_close(
            layer.lora_B.weight.grad, grad @ layer.lora_A.weight.T
        )
        assert layer.weight.grad is None
        assert layer.bias.grad is None
