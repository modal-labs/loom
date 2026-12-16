from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom.numerics import DType
from loom.train import temporary_update, training_optimizer


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_master_adamw_matches_fp32_and_isolates_temporary_updates(device: str) -> None:
    # Include a native FP32 leaf and a never-active parameter in the same group.
    model = nn.ParameterList(
        [
            torch.ones(5, dtype=d, device=device)
            for d in (torch.bfloat16, torch.float16, torch.float32, torch.bfloat16)
        ]
    )
    reference = deepcopy(model).float()
    runner, opt = training_optimizer(model, torch.device(device), 1e-3)
    ref = torch.optim.AdamW(
        reference.parameters(), lr=1e-3, fused=device == "cuda", foreach=False
    )
    for optimizer in (opt, ref):
        optimizer.param_groups[0]["amsgrad"] = True
    for i in range(5):
        for p, q in zip(model, reference, strict=True):
            if p is model[-1]:
                continue
            p.grad = torch.full_like(p, (i + 1) / 8)
            q.grad = p.grad.float()
        opt.step()
        ref.step()
        for p, q in zip(model, reference, strict=True):
            torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)
            if p is model[-1]:
                assert p not in opt.state
                continue
            state = dict(opt.state[p])
            if p.dtype != torch.float32:
                torch.testing.assert_close(state.pop("master"), q, rtol=0, atol=0)
            torch.testing.assert_close(state, ref.state[q], rtol=0, atol=0)
    before = deepcopy(opt.state_dict())
    with temporary_update(runner, opt) as scratch:
        torch.testing.assert_close(scratch.state_dict(), before, rtol=0, atol=0)
        scratch.step()
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p, q in zip(model, reference, strict=True):
        torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)


@pytest.mark.gpu
def test_bf16_moments_follow_fp32_adamw_without_bias() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = nn.ParameterList(
        [torch.randn(1 << 16, dtype=torch.bfloat16, device=device)]
    )
    models = (model, deepcopy(model), deepcopy(model))
    grad = torch.randn_like(model[0]) / 128
    optimizers = []
    for params, moments in zip(models, (DType.BF16, DType.BF16, DType.FP32)):
        _, optimizer = training_optimizer(params, device, 1e-3, moments=moments)
        for _ in range(1000):
            params[0].grad = grad
            optimizer.step()
        optimizers.append(optimizer)
    state, repeat, expected = (
        o.state[p[0]] for o, p in zip(optimizers, models, strict=True)
    )
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
    torch.testing.assert_close(state, repeat, rtol=0, atol=0)
    # Round-to-nearest stalls the second moment at under half of this value.
    ratio = state["exp_avg_sq"].float().mean() / expected["exp_avg_sq"].mean()
    assert abs(ratio - 1) < 0.005
    # Each weight has moved by about 1 after 1000 steps.
    assert (state["master"] - expected["master"]).abs().mean() < 0.02
    before = deepcopy(optimizers[0].state_dict())
    with temporary_update(model, optimizers[0]) as scratch:
        assert scratch.state[model[0]]["exp_avg"].dtype == torch.bfloat16
        scratch.step()
    torch.testing.assert_close(optimizers[0].state_dict(), before, rtol=0, atol=0)
