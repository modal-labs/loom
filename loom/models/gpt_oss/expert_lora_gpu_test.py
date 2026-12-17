"""B300 packed-expert LoRA backward against ordinary per-expert PyTorch autograd."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom._testing import small_gpt_oss_config
from loom.numerics import DType


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("rank", [8, 5])
@pytest.mark.parametrize("shared_outer", [True, False])
def test_packed_routed_expert_lora_backward(rank: int, shared_outer: bool) -> None:
    from loom.layers import build_moe_plan
    from loom.models.gpt_oss.experts import attach_expert_lora, routed_forward

    from .expert_lora_test import reference_forward
    from .packed_test import make_packed

    torch.manual_seed(842)
    config = small_gpt_oss_config()
    config.hidden_size, config.intermediate_size = 128, 96
    bank = make_packed(config).to("cuda")
    attach_expert_lora(bank, rank, shared_outer=shared_outer)
    with torch.no_grad():
        for p in bank.expert_lora.parameters():
            p.normal_(std=0.065)
    reference = deepcopy(bank)
    bank.moe_plan = build_moe_plan(
        "cuda",
        activation="clipped_swiglu",
        ordered_bf16_sum=True,
        save_preactivation=DType.BF16,
    )

    # Expert 0 is always routed, expert 2 is empty, and token-local expert order varies.
    rows = 73
    indices = torch.tensor(
        [[0, 1] if i % 5 == 0 else [3, 0] for i in range(rows)], device="cuda"
    )
    gates = torch.randn(rows, 2, device="cuda").softmax(-1).to(torch.bfloat16)
    states = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16) * 0.35
    # Strided signed cotangent, including masked contributions.
    upstream = torch.randn(128, rows, device="cuda", dtype=torch.bfloat16).T
    upstream[::11, :] = 0
    runs = []
    for model, forward in ((reference, reference_forward), (bank, routed_forward)):
        x = states.detach().clone().requires_grad_()
        w = gates.detach().clone().requires_grad_()
        y = forward(model, x, indices, w)
        y.backward(upstream)
        assert x.grad is not None and w.grad is not None
        values = {
            "output": y.detach(),
            "hidden_gradient": x.grad,
            "routing_gradient": w.grad,
        }
        for name, p in model.expert_lora.named_parameters():
            assert p.grad is not None, name
            assert p.dtype == p.grad.dtype == torch.float32
            assert p.grad.norm().item() > 0, name
            if p.ndim == 3:
                assert (p.grad[2] == 0).all(), name
            values[name] = p.grad
        assert all(
            p.grad is None
            for name, p in model.named_parameters()
            if not p.requires_grad
        )
        runs.append(values)
    expected, actual = runs
    for name in expected:
        a, b = expected[name].float(), actual[name].float()
        error = (b - a).norm() / a.norm()
        assert error < 0.03, (name, error.item())
