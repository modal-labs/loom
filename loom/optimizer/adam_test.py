from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom.optimizer import MasterAdamW
from loom.train import temporary_update, training_optimizer


@pytest.mark.parametrize(
    ("device", "offload", "master"),
    [
        ("cpu", False, False),
        pytest.param("cuda", False, False, marks=pytest.mark.gpu),
        pytest.param("cuda", True, False, marks=pytest.mark.gpu),
        pytest.param("cuda", True, True, marks=pytest.mark.gpu),
    ],
)
def test_master_adamw_matches_fp32_and_isolates_temporary_updates(
    device: str, offload: bool, master: bool
) -> None:
    # Include a native FP32 leaf and a never-active parameter in the same group.
    model = nn.ParameterList(
        [
            torch.ones(5, dtype=d, device=device)
            for d in (torch.bfloat16, torch.float16, torch.float32, torch.bfloat16)
        ]
    )
    reference = deepcopy(model).float()
    runner, opt = training_optimizer(
        model,
        torch.device(device),
        1e-3,
        offload_optimizer_state=offload,
        offload_master_weights=master,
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
            q.grad = p.grad.float()
        opt.step()
        ref.step()
        opt.synchronize_offload()
        for p, q in zip(model, reference, strict=True):
            torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)
            if p is model[-1]:
                assert p not in opt.state
                continue
            state = dict(opt.state[p])
            if p.dtype != torch.float32:
                assert state["master"].is_pinned() == master
                torch.testing.assert_close(
                    state.pop("master"), q, rtol=0, atol=0, check_device=False
                )
            assert state["step"].device == q.device
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                assert state[name].device.type == ("cpu" if offload else device)
                assert state[name].is_pinned() == offload
            torch.testing.assert_close(
                state, ref.state[q], rtol=0, atol=0, check_device=False
            )
    before = deepcopy(opt.state_dict())
    with temporary_update(runner, opt) as scratch:
        torch.testing.assert_close(scratch.state_dict(), before, rtol=0, atol=0)
        scratch.step()
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p, q in zip(model, reference, strict=True):
        torch.testing.assert_close(p, q.to(p.dtype), rtol=0, atol=0)
