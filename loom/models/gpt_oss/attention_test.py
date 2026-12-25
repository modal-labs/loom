from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers.context import TokenLayout
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.train import ActivationCheckpointing


def test_rectangular_cpu_attention_keeps_documents_independent() -> None:
    torch.manual_seed(28)
    attention = build_test_gpt_oss(dtype=torch.bfloat16).backbone.layers[0].self_attn
    docs = PackedDocuments.from_lengths((7, 7), "cpu")
    q, k, v = (
        torch.randn(
            2, 7, heads, attention.head_dim, dtype=torch.bfloat16, requires_grad=True
        )
        for heads in (4, 2, 2)
    )
    expected = attention._eager(q, k, v)
    actual = attention.attend(
        q.flatten(0, 1)[None],
        k.flatten(0, 1)[None],
        v.flatten(0, 1)[None],
        TokenLayout(documents=docs),
    ).view_as(q)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn_like(q)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k, v), grad),
        torch.autograd.grad(expected, (q, k, v), grad),
        atol=0,
        rtol=0,
    )


@reference_attention()
def test_gpt_oss_checkpointed_attention_matches_reference() -> None:
    pytest.importorskip("transformers")
    torch.manual_seed(21)
    model = build_test_gpt_oss(lora_rank=2)
    model.backbone.config.sliding_window = 3
    for layer in model.backbone.layers:
        if layer.self_attn.layer_type == "sliding_attention":
            layer.self_attn.sliding_window = 3
        sinks = layer.self_attn.sinks
        assert sinks is not None
        with torch.no_grad():
            sinks.copy_(sinks.new_tensor([-1.0, 0.5, 1.5, 3.0]))
        sinks.requires_grad_(True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_B." in name or name.endswith((".gate_B", ".up_B", ".down_A")):
                param.normal_(std=0.05)

    checkpointed = deepcopy(model)
    configure_gpt_oss_training(
        checkpointed,
        activation_checkpointing=ActivationCheckpointing.LAYER,
    )
    assert checkpointed.state_dict().keys() == model.state_dict().keys()
    assert checkpointed.checkpointing is ActivationCheckpointing.LAYER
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
