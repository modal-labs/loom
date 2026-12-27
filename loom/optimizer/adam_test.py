from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom.engine import _moe_replay
from loom.numerics import DType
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
            p.grad = torch.full_like(p, (i + 1) / 8, dtype=torch.float32)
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
def test_fp32_accumulation_preserves_small_gradients(device: str) -> None:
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

    with _moe_replay(model, 7):
        expected = accumulate(a, b)
    for grad in expected:
        assert grad.dtype == torch.float32
        assert (grad == 1 + 1 / 512).all()
    with _moe_replay(model, 8):
        torch.testing.assert_close(accumulate(b, a), expected, rtol=0, atol=0)
    opt.step()


@pytest.mark.parametrize(
    ("device", "offload"),
    [
        ("cpu", 0.0),
        pytest.param("cuda", 0.0, marks=pytest.mark.gpu),
        pytest.param("cuda", 0.5, marks=pytest.mark.gpu),
        pytest.param("cuda", 1.0, marks=pytest.mark.gpu),
    ],
)
def test_bf16_moments_replay(device: str, offload: float) -> None:
    # Native FP32 and master-backed parameters share the same gradient precision.
    model = nn.ParameterList(
        [
            torch.ones(2049, dtype=d, device=device)
            for d in (torch.bfloat16, torch.float32)
        ]
    )
    opt = MasterAdamW(
        model.parameters(),
        lr=0.001,
        fused=device == "cuda",
        foreach=False,
        moment_dtype=DType.BF16,
        offload_optimizer_state=offload,
        shards={},
    )
    cpu_rng = torch.get_rng_state()
    for p in model:
        p.grad_dtype = torch.float32
        p.grad = torch.linspace(-1, 1, p.numel(), device=device)
    opt.gradient_multiplier = torch.tensor(0.125, device=device)
    opt.step()
    opt.synchronize_offload()
    for i, p in enumerate(model):
        state = opt.state[p]
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
        assert state["exp_avg"].is_pinned() == (offload > 0.5 * i)
        assert p.grad is not None
        torch.testing.assert_close(
            state["exp_avg"].float().to(device), p.grad * 0.0125, atol=1e-9, rtol=0.008
        )
    assert not torch.equal(
        opt.state[model[0]]["exp_avg"].cpu(), opt.state[model[1]]["exp_avg"].cpu()
    )
    before = deepcopy(opt.state_dict())
    grads = [p.grad for p in model]
    with temporary_update(model, opt) as scratch:
        assert isinstance(scratch, MasterAdamW) and scratch.moment_dtype == DType.BF16
        scratch.step()
        expected = [p.detach().clone() for p in model]
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p, grad in zip(model, grads, strict=True):
        p.grad = grad
    opt.step()
    torch.testing.assert_close(list(model), expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), cpu_rng)


@pytest.mark.gpu
@pytest.mark.parametrize("offload", [False, True])
def test_bf16_moments_follow_fp32_adamw_without_bias(offload: bool) -> None:
    torch.manual_seed(0)
    model = nn.Parameter(torch.randn(1 << 16, dtype=torch.bfloat16, device="cuda"))
    params = (model, deepcopy(model), deepcopy(model))
    grad = torch.randn_like(model, dtype=torch.float32) / 128
    optimizers = []
    for p, moments in zip(params, (DType.BF16, DType.BF16, DType.FP32), strict=True):
        p.grad_dtype = torch.float32
        p.grad = grad
        opt = MasterAdamW(
            [p],
            lr=1e-3,
            fused=True,
            foreach=False,
            shards={},
            offload_optimizer_state=offload,
            moment_dtype=moments,
        )
        for _ in range(1000):
            opt.step()
        opt.synchronize_offload()
        optimizers.append(opt)
    state, repeat, expected = (
        o.state[p] for o, p in zip(optimizers, params, strict=True)
    )
    torch.testing.assert_close(state, repeat, rtol=0, atol=0)
    # Round-to-nearest stalls the second moment at under half of this value.
    ratio = state["exp_avg_sq"].float().mean() / expected["exp_avg_sq"].mean()
    assert abs(ratio - 1) < 0.005
    assert (state["master"] - expected["master"]).abs().mean() < 0.02
    # An FP32 optimizer converts these moments instead of inheriting their format.
    optimizers[2].load_state_dict(optimizers[0].state_dict())
    assert optimizers[2].state[params[2]]["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_moments_expert_partition(device: str) -> None:
    # Each EP interval starts on a different lane of a Philox block.
    grad = torch.linspace(-0.25, 0.25, 4 * 15 * 17, device=device).view(4, 15, 17).mT

    def update(offset: int, g: torch.Tensor) -> dict:
        p = nn.Parameter(torch.ones(g.shape, device=device))
        opt = MasterAdamW(
            [p],
            fused=device == "cuda",
            foreach=False,
            shards={},
            moment_dtype=DType.BF16,
            expert_offsets={p: offset},
        )
        p.grad = g
        for _ in range(3):
            opt.step()
        return opt.state[p]

    full = update(0, grad)
    shards = [update(i * g.numel(), g) for i, g in enumerate(grad.chunk(4))]
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            torch.cat([s[key] for s in shards]), full[key], rtol=0, atol=0
        )


def test_adamw_configuration() -> None:
    from loom import AdamW, TrainingConfig
    from loom.layers.linear import LoRALinear

    assert TrainingConfig().optimizer == AdamW(moment_dtype=DType.FP32)
    with pytest.raises(ValueError, match="fp32 or bf16"):
        AdamW(moment_dtype=DType.FP16)
    model = LoRALinear(nn.Linear(4, 6), rank=2)
    with pytest.raises(ValueError, match="full fine-tuning"):
        training_optimizer(
            model, torch.device("cpu"), 0.01, optimizer=AdamW(moment_dtype=DType.BF16)
        )
