from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.kernels.attention._testing import reference_attention
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.train import ActivationCheckpointing


@reference_attention()
def test_gpt_oss_checkpointed_attention_matches_reference() -> None:
    pytest.importorskip("transformers")
    torch.manual_seed(21)
    model = build_test_gpt_oss(eager=False, lora_rank=2)
    model.backbone.config.sliding_window = 3
    for layer in model.backbone.layers:
        if layer.self_attn.layer_type == "sliding_attention":
            layer.self_attn.sliding_window = 3
        sinks = layer.self_attn.sinks
        with torch.no_grad():
            sinks.copy_(sinks.new_tensor([-1.0, 0.5, 1.5, 3.0]))
        sinks.requires_grad_(True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_B." in name or (".expert_lora." in name and name.endswith("_B")):
                param.normal_(std=0.05)

    checkpointed = deepcopy(model)
    model.backbone.set_attn_implementation("eager")
    configure_gpt_oss_training(
        checkpointed,
        activation_checkpointing=ActivationCheckpointing.LAYER,
    )
    assert checkpointed.state_dict().keys() == model.state_dict().keys()
    assert all(layer.gradient_checkpointing for layer in checkpointed.backbone.layers)
    assert checkpointed.backbone.is_gradient_checkpointing
    assert not checkpointed.backbone.embed_tokens.weight.requires_grad
    assert [layer.self_attn.layer_type for layer in model.backbone.layers] == [
        "sliding_attention",
        "full_attention",
    ]
    ids = torch.randint(model.vocab_size, (1, 35))
    expected, actual = model(ids).float(), checkpointed(ids).float()
    torch.testing.assert_close(actual, expected, atol=0.0015, rtol=0.005)
    weights = torch.randn_like(expected)
    (actual * weights).mean().backward()
    (expected * weights).mean().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            other = checkpointed.get_parameter(name)
            assert param.grad is not None and other.grad is not None, name
            reference = param.grad.float()
            gradient = other.grad.float()
            assert torch.linalg.vector_norm(reference) > 0, name
            error = torch.linalg.vector_norm(gradient - reference)
            assert error < 0.03 * torch.linalg.vector_norm(reference), name
