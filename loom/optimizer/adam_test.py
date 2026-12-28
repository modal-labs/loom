from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom import DType, TrainingConfig
from loom.engine import _moe_replay
from loom.optimizer import AdamW, AdamWConfig
from loom.train import temporary_update, training_optimizer

_placements = pytest.mark.parametrize(
    ("device", "offload"),
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=pytest.mark.gpu),
        pytest.param("cuda", 0.5, marks=pytest.mark.gpu),
        pytest.param("cuda", True, marks=pytest.mark.gpu),
    ],
)


@_placements
def test_adamw_matches_fp32_and_isolates_temporary_updates(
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
    assert isinstance(opt, AdamW)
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


@_placements
def test_bf16_moments_replay(device: str, offload: float) -> None:
    x = torch.ones(2049, device=device)
    model = nn.ParameterList([x.bfloat16(), x])
    _, opt = training_optimizer(
        model,
        x.device,
        1e-3,
        optimizer=AdamWConfig(moment_dtype=DType.BF16),
        offload_optimizer_state=offload,
    )
    assert isinstance(opt, AdamW)
    rng = torch.get_rng_state()
    opt.initialize_device_state()
    assert set(opt.state) == set(model) - opt.offloaded
    assert all(state["step"].item() == 0 for state in opt.state.values())
    grad = torch.linspace(-1, 1, x.numel(), device=device)
    for p in model:
        p.grad = grad.clone()
    opt.gradient_multiplier = torch.tensor(0.125, device=device)
    opt.step()
    before = deepcopy(opt.state_dict())
    opt.initialize_device_state()
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for i, p in enumerate(model):
        state = opt.state[p]
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
        assert state["exp_avg"].is_pinned() == (offload > 0.5 * i)
        torch.testing.assert_close(
            state["exp_avg"].float().to(device), grad * 0.0125, atol=1e-9, rtol=0.008
        )
    a, b = (opt.state[p]["exp_avg"].cpu() for p in model)
    assert not torch.equal(a, b)
    with temporary_update(model, opt) as scratch:
        assert isinstance(scratch, AdamW) and scratch.moment_dtype == DType.BF16
        scratch.step()
        expected = [p.detach().clone() for p in model]
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p in model:
        p.grad = grad.clone()
    opt.step()
    torch.testing.assert_close(list(model), expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.gpu
@pytest.mark.parametrize("offload", [False, True])
def test_bf16_moments_follow_fp32_adamw_without_bias(offload: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(1 << 16, dtype=torch.bfloat16, device="cuda")
    grad = torch.randn_like(x, dtype=torch.float32) / 128

    def run(dtype: DType) -> torch.optim.Optimizer:
        model = nn.ParameterList([x.clone()])
        _, opt = training_optimizer(
            model,
            x.device,
            1e-3,
            optimizer=AdamWConfig(moment_dtype=dtype),
            offload_optimizer_state=offload,
        )
        model[0].grad = grad
        for _ in range(1000):
            opt.step()
        return opt

    saved = run(DType.BF16).state_dict()
    torch.testing.assert_close(run(DType.BF16).state_dict(), saved, rtol=0, atol=0)
    ref = run(DType.FP32)
    state, expected = saved["state"][0], ref.state_dict()["state"][0]
    # Round-to-nearest stalls the second moment at under half of this value.
    ratio = state["exp_avg_sq"].float().mean() / expected["exp_avg_sq"].mean()
    assert abs(ratio - 1) < 0.005
    assert (state["master"] - expected["master"]).abs().mean() < 0.02
    ref.load_state_dict(saved)
    assert ref.state_dict()["state"][0]["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_moments_expert_partition(device: str) -> None:
    # Each EP interval starts on a different lane of a Philox block.
    grad = torch.linspace(-0.25, 0.25, 5 * 15 * 17, device=device).view(5, 15, 17).mT

    def update(offset: int, g: torch.Tensor) -> dict:
        p = nn.Parameter(torch.ones(g.shape, device=device))
        opt = AdamW(
            [p],
            fused=device == "cuda",
            moment_dtype=DType.BF16,
            expert_offsets={p: offset},
        )
        p.grad = g
        for _ in range(3):
            opt.step()
        return opt.state[p]

    full = update(0, grad)
    shards = [
        update(i * grad[0].numel(), g) for i, g in enumerate(grad.split([1, 1, 1, 2]))
    ]
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(torch.cat([s[key] for s in shards]), full[key])


def test_adamw_configuration() -> None:
    from loom.layers.linear import LoRALinear

    assert TrainingConfig().optimizer == AdamWConfig(moment_dtype=DType.FP32)
    with pytest.raises(ValueError, match="fp32 or bf16"):
        AdamWConfig(moment_dtype=DType.FP16)
    model = LoRALinear(nn.Linear(4, 6), rank=2)
    with pytest.raises(ValueError, match="full fine-tuning"):
        training_optimizer(
            model,
            torch.device("cpu"),
            0.01,
            optimizer=AdamWConfig(moment_dtype=DType.BF16),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [DType.FP32, DType.BF16])
def test_batched_adamw_matches_individual_updates(dtype: DType) -> None:
    params = [nn.Parameter(torch.ones(n, device="cuda")) for n in (33, 2048, 8193)]
    single = deepcopy(params)
    opt = AdamW(params, fused=True, moment_dtype=dtype)
    ref = AdamW([{"params": [p]} for p in single], fused=True, moment_dtype=dtype)
    scaler = torch.amp.GradScaler("cuda", init_scale=8)
    for i in range(4):
        # The last leaf joins late. The overflow must skip the whole bucket.
        for j, (p, q) in enumerate(zip(params, single, strict=True)):
            if i == 0 and j == 2:
                continue
            q.grad = torch.randn_like(q)
            p.grad = scaler.scale(q.grad)
        if i == 2:
            assert params[0].grad is not None
            params[0].grad.fill_(torch.inf)
        else:
            ref.step()
        scaler.step(opt)
        scaler.update()
        for p, q in zip(params, single, strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            torch.testing.assert_close(
                opt.state.get(p), ref.state.get(q), rtol=0, atol=0
            )
