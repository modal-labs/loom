from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom.engine import _moe_replay
from loom.optimizer import MasterAdamW
from loom.train import temporary_update, training_optimizer


@pytest.mark.parametrize(
    ("device", "offload"),
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=pytest.mark.gpu),
        pytest.param("cuda", 0.5, marks=pytest.mark.gpu),
        pytest.param("cuda", True, marks=pytest.mark.gpu),
    ],
)
def test_master_adamw_matches_fp32_and_isolates_temporary_updates(
    device: str, offload: float
) -> None:
    # Include a native FP32 leaf and a never-active parameter in the same group.
    model = nn.ParameterList(
        [
            torch.ones(5, dtype=d, device=device)
            for d in (torch.bfloat16, torch.float16, torch.float32, torch.bfloat16)
        ]
    )
    # Half the bytes covers the first two parameters, including their masters.
    offloaded = set(model[:2] if offload == 0.5 else model) if offload else set()
    reference = deepcopy(model).float()
    runner, opt = training_optimizer(
        model, torch.device(device), 1e-3, offload_optimizer_state=offload
    )
    ref = torch.optim.AdamW(
        reference.parameters(), lr=1e-3, fused=device == "cuda", foreach=False
    )
    assert isinstance(opt, MasterAdamW)
    for optimizer in (opt, ref):
        optimizer.param_groups[0]["amsgrad"] = True
    for i in range(5):
        for p, q in zip(model, reference, strict=True):
            if p is model[-1]:
                continue
            p.grad = torch.full_like(p, (i + 1) / 8)
            q.grad = p.grad.float() * (1 / 3)
        opt.gradient_multiplier = 1 / 3
        opt.step()
        assert opt.gradient_multiplier is None
        ref.step()
        opt.synchronize_offload()
        for p, q in zip(model, reference, strict=True):
            torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)
            if p is model[-1]:
                assert p not in opt.state
                continue
            state = dict(opt.state[p])
            assert state["step"].device == q.device
            for name in state.keys() - {"step"}:
                assert state[name].is_pinned() == (p in offloaded)
                assert state[name].device.type == ("cpu" if p in offloaded else device)
            if p.dtype != torch.float32:
                torch.testing.assert_close(
                    state.pop("master"), q, rtol=0, atol=0, check_device=False
                )
            torch.testing.assert_close(
                state, ref.state[q], rtol=0, atol=0, check_device=False
            )
    before = deepcopy(opt.state_dict())
    with temporary_update(runner, opt) as scratch:
        torch.testing.assert_close(scratch.state_dict(), before, rtol=0, atol=0)
        scratch.step()
        assert not scratch.state
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p, q in zip(model, reference, strict=True):
        torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_accumulation_replays_across_leaf_order(device: str) -> None:
    model = nn.ParameterList(
        [torch.ones(2048, dtype=torch.bfloat16, device=device) for _ in range(2)]
    )
    model, opt = training_optimizer(model, torch.device(device), 0.01)
    a, b = model.parameters()

    def accumulate(
        x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        opt.zero_grad()
        (x + y).sum().backward()
        # A head recomputation must leave the running gradient untouched.
        (chunk,) = torch.autograd.grad((x * 2).sum(), x)
        assert (chunk == 2).all() and x.grad is not None and (x.grad == 1).all()
        ((x + y).sum() / 512).backward()
        assert a.grad is not None and b.grad is not None
        return a.grad, b.grad

    cpu_rng = torch.get_rng_state()
    with _moe_replay(model, 7):
        expected = accumulate(a, b)
    assert not torch.equal(*expected)
    with _moe_replay(model, 8):
        assert not torch.equal(accumulate(a, b)[0], expected[0])
    with _moe_replay(model, 7):
        torch.testing.assert_close(accumulate(b, a), expected, rtol=0, atol=0)
    opt.step()
    assert torch.equal(torch.get_rng_state(), cpu_rng)
