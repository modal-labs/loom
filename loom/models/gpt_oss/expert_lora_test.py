from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch.nn import functional as F

from loom.kernels.moe.mxfp4_reference import decode_weight
from loom.models.gpt_oss.experts import attach_expert_lora
from loom.models.gpt_oss.packed import PackedExperts

if TYPE_CHECKING:
    from .experts import DenseExperts


def reference_forward(
    bank: PackedExperts | DenseExperts,
    hidden: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Unfused oracle: independent linear algebra for each routed expert."""
    states = hidden.reshape(-1, hidden.size(-1))
    out = torch.zeros_like(states)
    adapter = bank.expert_lora
    if isinstance(bank, PackedExperts):
        gate_up = decode_weight(
            bank.gate_up_proj_blocks, bank.gate_up_proj_scales
        ).transpose(1, 2)
        down = decode_weight(bank.down_proj_blocks, bank.down_proj_scales).transpose(
            1, 2
        )
    else:
        gate_up, down = bank.gate_up_proj, bank.down_proj
    for expert in range(bank.num_experts):
        ga, ua, db = (
            (p if adapter.shared_outer else p[expert]).to(hidden.dtype)
            for p in (adapter.gate_A, adapter.up_A, adapter.down_B)
        )
        tokens, choices = torch.where(indices == expert)
        x = states[tokens]
        gu = x @ gate_up[expert] + bank.gate_up_proj_bias[expert]
        g = gu[:, ::2] + F.linear(F.linear(x, ga), adapter.gate_B[expert].to(x.dtype))
        u = gu[:, 1::2] + F.linear(F.linear(x, ua), adapter.up_B[expert].to(x.dtype))
        g = g.clamp(max=bank.limit)
        h = (u.clamp(-bank.limit, bank.limit) + 1) * (g * torch.sigmoid(g * bank.alpha))
        y = h @ down[expert] + bank.down_proj_bias[expert]
        y = y + F.linear(F.linear(h, adapter.down_A[expert].to(x.dtype)), db)
        out = out.index_add(0, tokens, y * weights[tokens, choices, None])
    return out.view_as(hidden)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("shared_outer", [True, False])
def test_expert_adapter_outputs_and_all_gradients(
    packed: bool, shared_outer: bool
) -> None:
    transformers = pytest.importorskip("transformers")
    from .experts import DenseExperts

    torch.manual_seed(17)
    config = transformers.GptOssConfig(
        hidden_size=32, intermediate_size=64, num_local_experts=5
    )
    if packed:
        from .packed_test import make_packed

        bank = make_packed(config)
    else:
        bank = DenseExperts(config, torch.float32).requires_grad_(False)
        for p in bank.parameters():
            p.normal_(std=0.05)
    dtype = bank.down_proj_bias.dtype
    indices = torch.tensor([[0, 1], [3, 0], [2, 0], [0, 1], [0, 3], [0, 1]])
    x = torch.randn(6, 32, dtype=dtype).requires_grad_()
    scores = torch.randn(indices.shape, dtype=dtype).requires_grad_()
    base = bank(x, indices, scores).detach()
    attach_expert_lora(bank, 3, shared_outer=shared_outer)
    torch.testing.assert_close(bank(x, indices, scores), base)
    ad = bank.expert_lora
    outer_count = 1 if shared_outer else 5
    assert sum(p.numel() for p in ad.parameters()) == 3 * 3 * (
        outer_count * 32 + 5 * 64
    )
    assert all(p.dtype == torch.float32 and p.requires_grad for p in ad.parameters())
    assert all(not p.requires_grad for p in bank.parameters(recurse=False))
    with torch.no_grad():
        for b in (ad.gate_B, ad.up_B, ad.down_B):
            b.normal_(std=0.1)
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


@pytest.mark.parametrize("shared_outer", [True, False])
def test_update_on_one_expert_changes_unseen_expert_only_when_shared(
    shared_outer: bool,
) -> None:
    from loom._testing import small_gpt_oss_config

    from .experts import DenseExperts

    torch.manual_seed(31)
    config = small_gpt_oss_config()
    bank = DenseExperts(config, torch.float32).requires_grad_(False)
    x = torch.randn(8, config.hidden_size)
    seen = torch.zeros(8, 1, dtype=torch.long)
    unseen = torch.ones_like(seen)
    scores = torch.ones(8, 1)
    base = bank(x, unseen, scores)
    attach_expert_lora(bank, 3, shared_outer=shared_outer)
    adapter = bank.expert_lora
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    before = bank(x, seen, scores)
    before.sum().backward()
    optimizer.step()

    assert not torch.equal(bank(x, seen, scores), before)
    # The unseen gate/up B rows are still zero. Only a shared down B
    # can combine the unseen expert's random down A with a learned update.
    assert not adapter.gate_B[1].any() and not adapter.up_B[1].any()
    assert torch.equal(bank(x, unseen, scores), base) == (not shared_outer)
