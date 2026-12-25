from __future__ import annotations

from math import sqrt
from typing import TYPE_CHECKING

import pytest
import torch
from torch.nn import functional as F

from loom.kernels.moe.weights.packed import PackedWeight
from loom.layers.expert_lora import ExpertLoRA
from loom.models.gpt_oss.experts import make_experts
from loom.numerics import DType

if TYPE_CHECKING:
    from loom.models.moe import ExpertBank


def reference_forward(
    bank: ExpertBank,
    hidden: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Unfused oracle: independent linear algebra for each routed expert."""
    states = hidden.reshape(-1, hidden.size(-1))
    out = torch.zeros_like(states)
    adapter = bank.expert_lora
    assert adapter is not None
    if bank.weight_format == DType.MXFP4:
        gate_up = PackedWeight(
            DType.MXFP4, bank.gate_up_proj_blocks, bank.gate_up_proj_scales
        ).dequantize()
        down = PackedWeight(
            DType.MXFP4, bank.down_proj_blocks, bank.down_proj_scales
        ).dequantize()
    else:
        gate_up, down = bank.gate_up_proj, bank.down_proj
    assert bank.gate_up_proj_bias is not None and bank.down_proj_bias is not None
    for expert in range(bank.num_experts):
        tokens, choices = torch.where(indices == expert)
        x = states[tokens]
        gu = F.linear(x, gate_up[expert]) + bank.gate_up_proj_bias[expert]
        g = gu[:, ::2] + F.linear(
            F.linear(x, adapter.gate_A.to(x.dtype)), adapter.gate_B[expert].to(x.dtype)
        )
        u = gu[:, 1::2] + F.linear(
            F.linear(x, adapter.up_A.to(x.dtype)), adapter.up_B[expert].to(x.dtype)
        )
        g = g.clamp(max=7)
        h = (u.clamp(-7, 7) + 1) * (g * torch.sigmoid(g * 1.702))
        y = F.linear(h, down[expert]) + bank.down_proj_bias[expert]
        y = y + F.linear(
            F.linear(h, adapter.down_A[expert].to(x.dtype)), adapter.down_B.to(x.dtype)
        )
        out = out.index_add(0, tokens, y * weights[tokens, choices, None])
    return out.view_as(hidden)


@pytest.mark.parametrize("packed", [False, True])
def test_expert_adapter_outputs_and_all_gradients(packed: bool) -> None:
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(17)
    config = transformers.GptOssConfig(
        hidden_size=32, intermediate_size=64, num_local_experts=5
    )
    if packed:
        from .packed_test import make_packed

        bank = make_packed(config)
    else:
        bank = make_experts(config, torch.float32).requires_grad_(False)
        for p in bank.parameters():
            p.normal_(std=0.05)
    dtype = bank.down_proj.dtype
    indices = torch.tensor([[0, 1], [3, 0], [2, 0], [0, 1], [0, 3], [0, 1]])
    x = torch.randn(6, 32, dtype=dtype).requires_grad_()
    scores = torch.randn(indices.shape, dtype=dtype).requires_grad_()
    base = bank(x, indices, scores).detach()
    bank.attach_lora((3,))
    torch.testing.assert_close(bank(x, indices, scores), base, rtol=0, atol=0)
    ad = bank.expert_lora
    assert ad is not None
    assert sum(p.numel() for p in ad.parameters()) == 3 * 3 * (32 + 5 * 64)
    assert all(p.dtype == torch.float32 and p.requires_grad for p in ad.parameters())
    assert all(not p.requires_grad for p in bank.parameters(recurse=False))
    bound = 1 / sqrt(config.hidden_size)
    for factor in (ad.gate_A, ad.up_A, ad.down_B):
        assert factor.count_nonzero() and factor.abs().max().item() <= bound
    with torch.no_grad():
        for factor in (ad.gate_B, ad.up_B, ad.down_A):
            assert not factor.any()
            factor.normal_(std=0.1)
    wanted = reference_forward(bank, x, indices, scores)
    actual = bank(x, indices, scores)
    probe = torch.randn_like(x)
    variables = (x, scores, *ad.parameters())
    expected = torch.autograd.grad(wanted, variables, probe)
    obtained = torch.autograd.grad(actual, variables, probe)
    # All six factors, including the shared factors that sum gradients across experts.
    for a, b in zip((actual, *obtained), (wanted, *expected), strict=True):
        relative = (a.float() - b.float()).norm() / b.float().norm()
        assert relative < (0.02 if packed else 5e-6)
    for p, grad in zip(ad.parameters(), obtained[2:], strict=True):
        assert grad.abs().sum()
        if p.ndim == 3:
            assert torch.count_nonzero(grad[4]) == 0


def test_training_one_expert_leaves_unrouted_expert_at_base() -> None:
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(23)
    config = transformers.GptOssConfig(
        hidden_size=32, intermediate_size=48, num_local_experts=2
    )
    bank = make_experts(config, torch.float32).requires_grad_(False)
    with torch.no_grad():
        for p in bank.parameters():
            p.normal_(std=0.05)

    def route(expert: int) -> torch.Tensor:
        return bank(x, torch.full((6, 1), expert), torch.ones(6, 1))

    x, probe = torch.randn(2, 6, 32).unbind()
    base = [route(expert).detach() for expert in range(2)]
    bank.attach_lora((3,))
    ad = bank.expert_lora
    assert ad is not None
    optimizer = torch.optim.AdamW(ad.parameters(), lr=0.01, weight_decay=0.1)
    for step in range(3):
        optimizer.zero_grad()
        (route(0) * probe).sum().backward()
        assert ad.down_B.grad is not None and bool(ad.down_B.grad.any()) == (step > 0)
        optimizer.step()
    assert not torch.equal(route(0), base[0])
    torch.testing.assert_close(route(1), base[1], rtol=0, atol=0)

    # Once routed, the previously idle expert receives gradients and updates.
    optimizer.zero_grad()
    (route(1) * probe).sum().backward()
    for name in ExpertLoRA.ZERO_FACTORS:
        grad = ad.get_parameter(name).grad
        assert grad is not None and grad[1].any() and not grad[0].any(), name
    optimizer.step()
    assert not torch.equal(route(1), base[1])
