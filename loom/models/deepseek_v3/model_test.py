from __future__ import annotations

import pytest
import torch

from loom.models import build_model


def test_deepseek_v3_routed_and_shared_gradients() -> None:
    pytest.importorskip("transformers")
    torch.manual_seed(13)
    model = build_model("deepseek-v3-tiny")
    assert model.ddp_find_unused_parameters
    ids = torch.tensor([[2, 3]])
    counts = model.expert_row_counts(ids)
    assert counts.shape == (1, 8)
    assert counts.sum() == 4  # excludes the shared expert
    model(ids).sum().backward()
    dense, routed = (layer.mlp for layer in model.backbone.layers)
    assert torch.count_nonzero(dense.up_proj.weight.grad)
    assert torch.count_nonzero(routed.gate.weight.grad)
    assert torch.count_nonzero(routed.shared_experts.up_proj.weight.grad)
    for expert, count in zip(routed.experts, counts[0], strict=True):
        if count:
            assert torch.count_nonzero(expert.up_proj.weight.grad)
        else:
            assert expert.up_proj.weight.grad is None
