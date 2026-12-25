from __future__ import annotations

from pathlib import Path

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.models.gpt_oss.model import GptOss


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


@reference_attention()
def test_expert_row_counts_include_idle_experts_in_layer_order() -> None:
    pytest.importorskip("transformers")
    model = build_test_gpt_oss()
    with torch.no_grad():
        for i, layer in enumerate(model.backbone.layers):
            router = layer.mlp.router
            router.weight.zero_()
            router.bias.zero_()
            router.bias[i : i + 2].fill_(1)
    counts = model.expert_row_counts(torch.tensor([[1, 2, 3]]))
    assert counts.tolist() == [[3, 3, 0, 0], [0, 3, 3, 0]]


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


@pytest.mark.gpu(sm=(100, 103))
def test_mixed_adapter_swap_matches_exact_ranks(tmp_path: Path) -> None:
    from loom._sft import sft_step
    from loom.checkpoint import save_adapter
    from loom.engine import Microbatch
    from loom.train import Trainer, TrainingConfig

    adapters = [LoRAConfig(4, train_mlp=False, train_unembed=False), LoRAConfig(8)]
    torch.manual_seed(17)
    exact = build_test_gpt_oss(
        device="cuda", dtype=torch.bfloat16, lora_adapters=adapters
    )
    torch.manual_seed(17)
    pooled = build_test_gpt_oss(
        device="cuda", dtype=torch.bfloat16, max_lora_rank=16, num_adapters=2
    )
    exact.base_model_name_or_path = pooled.base_model_name_or_path = "fixtures/seed17"
    for param in exact.parameters():
        if param.requires_grad:
            torch.nn.init.normal_(param, std=0.02)
    config = TrainingConfig(
        head_chunk_size=32,
    )
    ids = torch.randint(exact.vocab_size, (2, 49), device="cuda")
    mixed = Microbatch(ids, adapter_slots=torch.tensor([0, 1], device="cuda"))
    with (
        Trainer(exact, config, lr=0.001) as ref,
        Trainer(pooled, config, lr=0.001) as training,
    ):
        # Reuse a trained slot for a narrower, attention-only adapter.
        training.add_adapter(LoRAConfig(8), slot=0, seed=42)
        sft_step(training, [Microbatch(ids[:1])])
        training.remove_adapter(slot=0)
        for slot in range(2):
            save_adapter(exact, tmp_path / str(slot), adapter_slot=slot)
            training.load_adapter(tmp_path / str(slot), slot=slot)
        expected, actual = sft_step(ref, [mixed]), sft_step(training, [mixed])
        assert actual.loss == pytest.approx(expected.loss)
        assert actual.grad_norm == pytest.approx(expected.grad_norm)
        for name, param in exact.named_parameters():
            other = pooled.get_parameter(name)
            if not param.numel():
                assert other.grad is None and other not in training.optimizer.state
            elif param.requires_grad:
                active = tuple(slice(size) for size in param.shape)
                torch.testing.assert_close(other[active], param)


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
    original = {
        k: adapted.convert_hf_weight(k, v) for k, v in stock.state_dict().items()
    }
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
