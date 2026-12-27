"""User-facing local MoE against explicit per-token dense projections."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom import DType
from loom.layers import ExpertOutputNorm, MoEActivation, build_moe_plan, run_moe


def test_grouped_routes_accumulate_in_fp32_in_slot_order() -> None:
    plan = build_moe_plan("cpu")
    states = torch.zeros(2, 2, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, 1], [0, 1, 2]])
    scores = torch.ones_like(ids, dtype=torch.float32)
    gate = states.new_zeros(3, 2, 2)
    down = states.new_zeros(3, 2, 1)
    bias = states.new_tensor([[256, 2**24], [-256, -(2**24)], [1, 1]])
    # Adding one to 256 survives FP32 accumulation but is lost in BF16.
    # At 2**24 even FP32 loses it unless the two large terms cancel first.
    out = run_moe(plan, states, ids, scores, gate, down, down_bias=bias)
    torch.testing.assert_close(out, states.new_tensor([[1, 0], [1, 1]]), atol=0, rtol=0)


@pytest.mark.parametrize("activation", list(MoEActivation))
@pytest.mark.parametrize("rank", [0, 3])
def test_run_moe_local_without_distributed(
    activation: MoEActivation, rank: int
) -> None:
    torch.manual_seed(7)
    e, h, i = 4, 5, 7

    def w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape) * 0.4).requires_grad_()

    width = 2 * i if activation.gated else i
    x, gu, down = w(3, h), w(e, width, h), w(e, h, i)
    bg, bd = w(e, width), w(e, h)
    ids = torch.tensor([[0, 1], [2, 1], [0, 2]])
    scores = w(*ids.shape)
    factors = None
    if rank:
        gu, down = gu.detach(), down.detach()
        factors = (w(rank, h), w(e, i, rank), w(e, rank, i), w(h, rank))
        if activation.gated:
            factors = (w(rank, h), w(e, i, rank), *factors)
    norm = None
    if activation is MoEActivation.RELU2:
        norm = ExpertOutputNorm(torch.randn(e, h), 1e-12)
    plan = build_moe_plan(x.device, activation=activation)
    y = run_moe(
        plan,
        x,
        ids,
        scores,
        gu,
        down,
        gate_up_bias=bg,
        down_bias=bd,
        output_norm=norm,
        lora=factors,
    )
    result = []
    for t, experts in enumerate(ids):
        outs = []
        for slot, n in enumerate(experts):
            pre = F.linear(x[t], gu[n], bg[n])
            g, u = (pre[::2], pre[1::2]) if activation.gated else (None, pre)
            if factors:
                ua, ub, da, db = factors[-4:]
                if g is not None:
                    ga, gb = factors[:2]
                    g = g + gb[n] @ (ga @ x[t])
                u = u + ub[n] @ (ua @ x[t])
            if activation is MoEActivation.RELU2:
                act = u.relu().square()
            elif g is None:
                act = (16 * torch.tanh(u / 16)).relu().square()
            elif activation is MoEActivation.CLIPPED_SWIGLU:
                g = g.clamp(max=7)
                act = (u.clamp(-7, 7) + 1) * g * torch.sigmoid(1.702 * g)
            elif activation is MoEActivation.CLAMPED_SWIGLU:
                act = F.silu(g.clamp(max=10)) * u.clamp(-10, 10)
            elif activation is MoEActivation.SWIGLU:
                act = F.silu(g) * u
            else:
                act = (
                    (4 * torch.tanh(g / 4))
                    * torch.sigmoid(g)
                    * (25 * torch.tanh(u / 25))
                )
            out = F.linear(act, down[n], bd[n])
            if factors:
                out = out + db @ (da[n] @ act)
            if norm is not None:
                out = F.rms_norm(out, (h,), norm.weight[n], norm.eps)
            outs.append(out * scores[t, slot])
        result.append(torch.stack(outs).sum(dim=0))
    reference = torch.stack(result)
    leaves = (x, scores, bg, bd, *(factors or (gu, down)))
    dy = torch.randn_like(y)
    torch.testing.assert_close(y, reference)
    for got, want in zip(
        torch.autograd.grad(y, leaves, dy),
        torch.autograd.grad(reference, leaves, dy),
        strict=True,
    ):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("torch", marks=pytest.mark.gpu(sm_min=90)),
        pytest.param("cute", marks=pytest.mark.gpu(sm=(100, 103))),
    ],
)
def test_frozen_moe_replay_saves_and_gradients(backend: str) -> None:
    torch.manual_seed(133)
    # Distinct H, I and 2I let us identify expanded expert activations by shape.
    t, e, h, i, r = 137, 3, 384, 128, 16
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(2 * t, device=x.device).view(t, 2) % e
    scores = torch.rand(t, 2, device=x.device, requires_grad=True)

    def weight(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=x.device) * shape[-1] ** -0.5

    gate, down = weight(e, 2 * i, h).bfloat16(), weight(e, h, i).bfloat16()
    shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
    lora = tuple(weight(*shape).requires_grad_() for shape in shapes)
    plan = build_moe_plan(x.device, backend=backend, activation="clipped_swiglu")
    assert plan.save_preactivation == DType.MXFP8
    saved: list[tuple[torch.dtype, torch.Size]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append((tensor.dtype, tensor.shape))
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = run_moe(plan, x, ids, scores, gate, down, lora=lora)
    # All LoRA factors are nonzero, as after an update. A zero down-A
    # hides the difference between adding to BF16 and FP32 projections.
    with torch.no_grad():
        scored = run_moe(plan, x, ids, scores, gate, down, lora=lora)
    assert torch.equal(scored.view(torch.int16), actual.view(torch.int16))
    rows = ids.numel()
    assert (torch.float8_e4m3fn, (rows, 2 * i)) in saved
    assert (torch.uint8, (rows, 2 * i // 32)) in saved
    # For exact router gradients, CuTe replays the down projection from its
    # narrower input. Torch keeps the unweighted expert output instead.
    router_width = i if backend == "cute" else h
    wide_saves = [
        (dtype, shape)
        for dtype, shape in saved
        if dtype in (torch.bfloat16, torch.float32)
        and shape.numel() in (rows * i, rows * 2 * i, rows * h)
    ]
    assert wide_saves == [(torch.bfloat16, (rows, router_width))]

    bf16 = build_moe_plan(
        x.device,
        backend=backend,
        activation=plan.activation,
        save_preactivation=DType.BF16,
    )
    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        expected = run_moe(bf16, x, ids, scores, gate, down, lora=lora)
    assert (torch.bfloat16, (rows, 2 * i)) in saved
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(actual)
    leaves = (x, scores, *lora)
    for name, got, ref in zip(
        ("x", "scores", "gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B"),
        torch.autograd.grad(actual, leaves, dy),
        torch.autograd.grad(expected, leaves, dy),
        strict=True,
    ):
        if name == "scores":
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            continue
        error = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
        assert error < 0.055, (name, error.item())
