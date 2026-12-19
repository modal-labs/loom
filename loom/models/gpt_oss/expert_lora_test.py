from __future__ import annotations

from math import sqrt
from typing import TYPE_CHECKING

import pytest
import torch
from torch.nn import functional as F

from loom.kernels.moe.weights.mxfp4_decode import decode_weight
from loom.layers.expert_lora import ExpertLoRA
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
    assert adapter is not None
    if isinstance(bank, PackedExperts):
        gate_up = decode_weight(bank.gate_up_proj_blocks, bank.gate_up_proj_scales)
        down = decode_weight(bank.down_proj_blocks, bank.down_proj_scales)
    else:
        gate_up, down = bank.gate_up_proj, bank.down_proj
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
        g = g.clamp(max=bank.limit)
        h = (u.clamp(-bank.limit, bank.limit) + 1) * (g * torch.sigmoid(g * bank.alpha))
        y = F.linear(h, down[expert]) + bank.down_proj_bias[expert]
        y = y + F.linear(
            F.linear(h, adapter.down_A[expert].to(x.dtype)), adapter.down_B.to(x.dtype)
        )
        out = out.index_add(0, tokens, y * weights[tokens, choices, None])
    return out.view_as(hidden)


@pytest.mark.parametrize("packed", [False, True])
def test_expert_adapter_outputs_and_all_gradients(packed: bool) -> None:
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
    bank.attach_lora((3,))
    torch.testing.assert_close(bank(x, indices, scores), base, rtol=0, atol=0)
    ad = bank.expert_lora
    assert ad is not None
    assert sum(p.numel() for p in ad.parameters()) == 3 * 3 * (32 + 5 * 64)
    assert all(p.dtype == torch.float32 and p.requires_grad for p in ad.parameters())
    assert all(not p.requires_grad for p in bank.parameters(recurse=False))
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


def test_shared_factors_start_random_and_expert_factors_zero() -> None:
    hidden, bound, scales = 32, 1 / sqrt(32), (4.0, 0.5)

    def build(slot_scales: tuple[float, ...] | None) -> ExpertLoRA:
        torch.manual_seed(31)
        return ExpertLoRA(
            hidden,
            48,
            5,
            4,
            "cpu",
            num_adapters=2,
            slot_ranks=(4, 3),
            slot_scales=slot_scales,
        )

    unscaled, lora = build(None), build(scales)
    assert {name for name, _ in lora.named_parameters(recurse=False)} == {
        *ExpertLoRA.ZERO_FACTORS,
        *ExpertLoRA.RANDOM_FACTORS,
    }
    for slot, scale in enumerate(scales):
        adapter = lora.adapter_for_slot(slot)
        reference = unscaled.adapter_for_slot(slot)
        for name in ExpertLoRA.ZERO_FACTORS:
            factor = adapter.get_parameter(name)
            assert len(factor) == 5 and not factor.any(), name
        for name in ExpertLoRA.RANDOM_FACTORS:
            drawn = reference.get_parameter(name)
            # Uniform draws approach the bound, which also excludes 1 / sqrt(48).
            assert (
                drawn.count_nonzero()
                and 0.9 * bound < drawn.abs().max().item() <= bound
            )
            expected = drawn * scale if name == "down_B" else drawn
            torch.testing.assert_close(
                adapter.get_parameter(name), expected, rtol=0, atol=0, msg=name
            )

    meta = ExpertLoRA(hidden, 48, 5, 4, "meta", slot_scales=(2.0,))
    assert all(p.is_meta and p.requires_grad for p in meta.parameters())
    assert meta.down_A.shape == (5, 4, 48) and meta.down_B.shape == (hidden, 4)

    frozen = ExpertLoRA(hidden, 48, 5, 0, "cpu", num_adapters=2, slot_ranks=(0, 2))
    direct = list(frozen.parameters(recurse=False))
    assert all(p.numel() == 0 and not p.requires_grad for p in direct)
    frozen.reset_factors(scale=2.0)
    assert frozen.adapter_for_slot(1).gate_A.count_nonzero()

    lora.rank = 2
    lora.reset_factors(scale=4.0, generator=torch.Generator().manual_seed(5))
    assert lora.gate_A[:2].count_nonzero() and not lora.gate_A[2:].any()
    assert lora.down_B[:, :2].count_nonzero() and not lora.down_B[:, 2:].any()

    for bad in (
        (0.0,),
        (-1.0,),
        (float("inf"),),
        (float("nan"),),
        (torch.finfo(torch.float32).max * 2,),
        (True,),
        (1.0, 1.0),
    ):
        with pytest.raises(ValueError, match="positive expert adapter scale per slot"):
            ExpertLoRA(hidden, 48, 5, 4, "cpu", slot_scales=bad)
    with pytest.raises(ValueError, match="positive expert adapter scale"):
        lora.reset_factors(scale=0.0)
    with pytest.raises(ValueError, match="positive expert adapter scale"):
        lora.reset_factors(scale=torch.finfo(torch.float32).max * 2)


def _two_experts() -> DenseExperts:
    transformers = pytest.importorskip("transformers")
    from .experts import DenseExperts

    config = transformers.GptOssConfig(
        hidden_size=32, intermediate_size=48, num_local_experts=2
    )
    bank = DenseExperts(config, torch.float32).requires_grad_(False)
    with torch.no_grad():
        for p in bank.parameters():
            p.normal_(std=0.05)
    return bank


def _route(bank: DenseExperts, x: torch.Tensor, expert: int) -> torch.Tensor:
    ids = torch.full((len(x), 1), expert)
    return bank(x, ids, torch.ones(len(x), 1))


@pytest.mark.parametrize("adamw", [False, True])
def test_training_one_expert_leaves_unrouted_expert_at_base(adamw: bool) -> None:
    torch.manual_seed(23)
    bank = _two_experts()
    x, probe = torch.randn(2, 6, 32).unbind()
    base = [_route(bank, x, expert).detach() for expert in range(2)]
    bank.attach_lora((3,))
    ad = bank.expert_lora
    assert ad is not None
    optimizer = (
        torch.optim.AdamW(ad.parameters(), lr=0.01, weight_decay=0.1)
        if adamw
        else torch.optim.SGD(ad.parameters(), lr=0.1)
    )
    for step in range(3 if adamw else 1):
        optimizer.zero_grad()
        (_route(bank, x, 0) * probe).sum().backward()
        # down_B first receives a gradient once down_A has left zero.
        assert ad.down_B.grad is not None
        assert bool(ad.down_B.grad.any()) == (step > 0)
        optimizer.step()
        for name in ExpertLoRA.ZERO_FACTORS:
            assert not ad.get_parameter(name)[1].any(), name
    assert not torch.equal(_route(bank, x, 0), base[0])
    torch.testing.assert_close(_route(bank, x, 1), base[1], rtol=0, atol=0)


def test_rare_expert_learns_after_shared_factors_train() -> None:
    torch.manual_seed(29)
    bank = _two_experts()
    x, probe = torch.randn(2, 6, 32).unbind()
    base = _route(bank, x, 1).detach()
    bank.attach_lora((3,))
    ad = bank.expert_lora
    assert ad is not None
    optimizer = torch.optim.AdamW(ad.parameters(), lr=0.01, weight_decay=0.1)
    for expert in (0, 0, 0, 1):
        optimizer.zero_grad()
        (_route(bank, x, expert) * probe).sum().backward()
        optimizer.step()
    for name in ExpertLoRA.ZERO_FACTORS:
        grad = ad.get_parameter(name).grad
        assert grad is not None and grad[1].any() and not grad[0].any(), name
    assert not torch.equal(_route(bank, x, 1), base)
