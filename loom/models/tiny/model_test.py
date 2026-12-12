from __future__ import annotations

import torch

from loom.models import build_model


def test_empty_experts_get_zero_gradients_and_routing_histogram() -> None:
    model = build_model("tiny-moe")
    # One token routes to two of the four experts. Empty experts must still
    # participate in gradient reduction when another rank has tokens for them.
    ids = torch.tensor([[7]])
    counts = model.expert_row_counts(ids)
    assert counts.shape == (2, 4)
    assert torch.equal(counts.sum(dim=1), torch.tensor([2, 2]))
    model(ids).sum().backward()
    for layer, layer_counts in zip(model.layers, counts, strict=True):
        for expert, count in zip(layer.mlp.experts, layer_counts, strict=True):
            for parameter in expert.parameters():
                assert parameter.grad is not None
                if count == 0:
                    assert torch.count_nonzero(parameter.grad) == 0
