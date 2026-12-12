from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom.models import build_model
from loom.models.gpt_oss import configure_gpt_oss_training


@pytest.mark.parametrize("attention", ["eager", "flex"])
def test_gpt_oss_checkpointed_attention_matches_reference(attention: str) -> None:
    pytest.importorskip("transformers")
    if attention == "flex" and not torch.cuda.is_available():
        pytest.skip("the HF sink-aware FlexAttention implementation requires CUDA")
    device = "cuda" if attention == "flex" else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(21)
    model = build_model("gpt-oss-tiny", device=device, dtype=dtype, lora_rank=2)
    model.backbone.config.sliding_window = 3
    for layer in model.backbone.layers:
        if layer.attention_type == "sliding_attention":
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
    configure_gpt_oss_training(
        checkpointed, attention=attention, checkpoint_layers=True
    )
    assert checkpointed.state_dict().keys() == model.state_dict().keys()
    assert all(layer.gradient_checkpointing for layer in checkpointed.backbone.layers)
    assert checkpointed.backbone.is_gradient_checkpointing
    assert not checkpointed.backbone.embed_tokens.weight.requires_grad
    assert [layer.attention_type for layer in model.backbone.layers] == [
        "sliding_attention",
        "full_attention",
    ]
    ids = torch.randint(model.vocab_size, (1, 35), device=device)
    expected, actual = model(ids).float(), checkpointed(ids).float()
    torch.testing.assert_close(actual, expected, atol=0.0015, rtol=0.005)
    # Loss-scale the FP16 run so small adapter gradients stay out of the subnormal range.
    weights = torch.randn_like(expected) * 1024
    (actual * weights).mean().backward()
    (expected * weights).mean().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            reference = param.grad.float()
            gradient = checkpointed.get_parameter(name).grad.float()
            assert torch.linalg.vector_norm(reference) > 0, name
            error = torch.linalg.vector_norm(gradient - reference)
            assert error < 0.03 * torch.linalg.vector_norm(reference), name
