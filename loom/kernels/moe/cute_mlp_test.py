"""Validate local MoE activation families, ragged routes and LoRA gradients on Blackwell."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )


pytestmark = pytest.mark.gpu(sm=(100, 103))


def _gate(g: torch.Tensor, u: torch.Tensor, activation: str) -> torch.Tensor:
    g, u = g.float(), u.float()
    if activation == "clipped_swiglu":
        g = g.clamp(max=7)
        z = g * torch.sigmoid(g * 1.702) * (u.clamp(-7, 7) + 1)
    elif activation == "softcapped_swiglu":
        z = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    else:
        z = F.silu(g) * u
    return z.bfloat16()


def test_gpt_oss_fused_backward_at_clamp_endpoints() -> None:
    from loom.kernels.moe.cute_epilogues import expert_epilogues

    gate = [6.96875, 7.0, 7.03125, 2.0, 2.0, 2.0, 2.0, 2.0]
    up = [1.0, 1.0, 1.0, -7.03125, -7.0, 0.0, 7.0, 7.03125]
    pre = (
        torch.tensor(
            list(zip(gate, up, strict=True)), dtype=torch.bfloat16, device="cuda"
        )
        .flatten()
        .repeat(8, 16)
        .requires_grad_()
    )
    # An identity down projection lets us supply the activation gradient directly.
    grad = torch.ones(8, 128, device=pre.device, dtype=pre.dtype)
    down = torch.eye(128, device=pre.device, dtype=pre.dtype).unsqueeze(0)
    cu = torch.tensor([0, 8], device=pre.device, dtype=torch.int32)
    reference = _gate(pre[:, ::2], pre[:, 1::2], "clipped_swiglu")
    expected = torch.autograd.grad(reference, pre, grad)[0]
    _, _, adjoint, _ = expert_epilogues("clipped_swiglu")
    result = adjoint(grad, down, pre.detach(), cu_seqlens_m=cu, tuned=False)
    torch.testing.assert_close(result["D"], expected, atol=0, rtol=0.008)


@pytest.mark.parametrize(
    ("activation", "only_down_b"),
    [
        ("softcapped_swiglu", False),
        ("clipped_swiglu", False),
        # Down-B-only backward skips the activation adjoint.
        ("swiglu", True),
    ],
)
def test_rank_five_and_partial_gradients(activation: str, only_down_b: bool) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp

    pytest.importorskip("quack")
    torch.manual_seed(2026)
    e, h, i, rank = 3, 256, 256, 5
    counts = [67, 0, 91]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)

    def sample(
        shape: Sequence[int], train: bool = False, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        value = torch.randn(shape, dtype=dtype, device="cuda") * 0.0625
        return value.requires_grad_(train)

    x = sample((sum(counts), h), not only_down_b)
    w = sample((e, 2 * i, h))
    v = sample((e, h, i))
    shapes = ((rank, h), (e, i, rank), (rank, h), (e, i, rank), (e, rank, i), (h, rank))
    factors = tuple(
        sample(s, not only_down_b or j == 5, torch.float32)
        for j, s in enumerate(shapes)
    )
    ga, gb, ua, ub, da, db = [q.bfloat16() for q in factors]
    outputs = []
    for j, rows in enumerate(x.split(counts)):
        gu = F.linear(rows, w[j])
        gate = (gu[:, ::2] + F.linear(F.linear(rows, ga), gb[j])).float()
        up = (gu[:, 1::2] + F.linear(F.linear(rows, ua), ub[j])).float()
        z = _gate(gate, up, activation)
        outputs.append(F.linear(z, v[j]) + F.linear(F.linear(z, da[j]), db))
    ref = torch.cat(outputs)
    # Carry shared A's autograd edges through a precomputed concatenation.
    shared = F.linear(x, torch.cat((ga, ua)))
    y = routed_mlp(
        x,
        ends,
        w,
        v,
        lora=factors,
        shared_reduced=shared,
        activation=activation,
    )
    dy = torch.randn_like(y)
    leaves = [a for a in [x, *factors] if a.requires_grad]
    actual = [y, *torch.autograd.grad(y, leaves, dy)]
    expected = [ref, *torch.autograd.grad(ref, leaves, dy)]
    for got, want in zip(actual, expected, strict=True):
        err = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-8)
        assert err < 0.025, err.item()


@pytest.mark.parametrize(
    ("activation", "biases"), [("swiglu", False), ("clipped_swiglu", True)]
)
def test_trainable_expert_weights_and_biases(activation: str, biases: bool) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp

    pytest.importorskip("quack")
    torch.manual_seed(123)
    e, h, i = 3, 256, 128
    counts = [97, 0, 113]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    x = torch.randn(
        sum(counts), h, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    w = (
        torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.25
    ).requires_grad_()
    v = (
        torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.125
    ).requires_grad_()
    gb = torch.randn(e, 2 * i, device="cuda", requires_grad=True) if biases else None
    db = torch.randn(e, h, device="cuda", requires_grad=True) if biases else None
    parts = []
    for j, part in enumerate(x.split(counts)):
        pre = F.linear(part, w[j])
        if gb is not None:
            pre = pre + gb[j].bfloat16()
        out = F.linear(_gate(pre[:, ::2], pre[:, 1::2], activation), v[j])
        parts.append(out + db[j].bfloat16() if db is not None else out)
    ref = torch.cat(parts)
    actual = routed_mlp(
        x, ends, w, v, activation=activation, gate_up_bias=gb, down_bias=db
    )
    dy = torch.randn_like(x)
    leaves = tuple(t for t in (x, w, v, gb, db) if t is not None)
    grads = torch.autograd.grad(actual, leaves, dy)
    want = torch.autograd.grad(ref, leaves, dy)
    for a, b in zip((actual, *grads), (ref, *want), strict=True):
        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert err < 0.02, err.item()


def test_expert_bias_skewed_segments() -> None:
    from loom.kernels.moe.cute_mlp import _add_expert_bias

    # Empty experts, an unaligned final tile, and a long run where BF16
    # accumulation would lose most of the unit contributions.
    counts = [0, 3, 8193, 0, 19]
    cu = torch.tensor([0, *counts], device="cuda").cumsum(0, dtype=torch.int32)
    x = torch.randn(sum(counts), 192, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(
        len(counts), 192, device=x.device, dtype=x.dtype, requires_grad=True
    )
    ids = torch.searchsorted(cu[1:], torch.arange(len(x), device=x.device), right=True)
    y = _add_expert_bias(x.requires_grad_(), bias, ids, cu)
    torch.testing.assert_close(y, x + bias[ids], rtol=0, atol=0)
    grad = torch.randint(-5, 6, (192, len(x)), device=x.device).bfloat16().T
    grad[:, 0] = 1
    dx, db = torch.autograd.grad(y, (x, bias), grad)
    expected = torch.stack([g.float().sum(0) for g in grad.split(counts)]).bfloat16()
    assert torch.equal(dx, grad) and torch.equal(db, expected)


@pytest.mark.parametrize("rank, mxfp8", [(0, False), (32, False), (0, True)])
def test_local_replay_matches_expanded_rows(rank: int, mxfp8: bool) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp
    from loom.kernels.moe.routing.expert_mix import ordered_sum
    from loom.kernels.moe.routing.rows import DispatchRows
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.moe import _project_source, build_moe_plan, run_moe
    from loom.numerics import DType

    torch.manual_seed(35)
    experts, hidden, width = 4, 512, 256

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

    x = sample(149, hidden).requires_grad_()
    dy = torch.randn_like(x)
    gate, down = sample(experts, 2 * width, hidden), sample(experts, hidden, width)
    ids = torch.rand(149, experts - 1, device=x.device).topk(2).indices
    scores = torch.rand_like(ids, dtype=torch.float32, requires_grad=True)
    if rank:
        shapes = ((rank, hidden), (experts, width, rank)) * 2 + (
            (experts, rank, width),
            (hidden, rank),
        )
        lora = tuple(sample(*s).float().requires_grad_() for s in shapes)
        trainable = lora
    else:
        lora = None
        trainable = (gate.requires_grad_(), down.requires_grad_())
    plan = build_moe_plan(
        x.device, ordered_bf16_sum=True, save_preactivation=DType.MXFP8
    )

    rng = SeedGenerator(33, x.device)
    seed = rng.state_dict()
    if mxfp8:
        gate = MXFP8TrainingWeight(gate, grad_rng=rng)
        down = MXFP8TrainingWeight(down, grad_rng=rng)

    # Execute the same projections with explicit dispatch and a separate mix.
    keys, order = ids.flatten().sort(stable=True)
    inverse = order.argsort()
    ends = torch.searchsorted(keys, torch.arange(1, experts + 1, device=x.device)).int()

    def dispatch(t: torch.Tensor) -> torch.Tensor:
        return DispatchRows.apply(t, order // 2, inverse, 2)

    rows = routed_mlp(
        dispatch(x),
        ends,
        gate,
        down,
        lora=lora,
        shared_reduced=dispatch(_project_source(x, lora)) if lora else None,
        save_preactivation=plan.save_preactivation,
    )
    reference = ordered_sum(rows, scores, order, inverse)
    leaves = (x, scores, *trainable)
    expected = torch.autograd.grad(reference, leaves, dy)
    after = rng.state_dict()
    rng.load_state_dict(seed)

    def check_saved(tensor: torch.Tensor) -> torch.Tensor:
        # Neither the expanded input nor the unweighted output should survive
        # forward. Replay keeps the narrower, exact down projection input.
        if tensor.dtype == x.dtype:
            assert tensor.shape != (ids.numel(), hidden)
        if tensor.dtype == torch.float8_e4m3fn:
            # No quantized transpose or vertically cast gate input.
            assert tensor.ndim == 2 and tensor.size(0) == ids.numel()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(check_saved, lambda x: x):
        actual = run_moe(plan, x, ids, scores, gate, down, lora=lora)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, leaves, dy), expected, rtol=0, atol=0
    )
    assert rng.state_dict() == after


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_local_packed_dispatch_matches_expanded_rows(fmt: str) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp
    from loom.kernels.moe.routing.rows import CombineRows, DispatchRows
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.moe import build_moe_plan, run_moe

    torch.manual_seed(50)
    x = torch.randn(149, 352, dtype=torch.bfloat16, device="cuda")
    x[0] = 0
    x.requires_grad_()
    dy = torch.randn_like(x)
    ids = torch.rand(149, 3, device=x.device).topk(2).indices
    scores = torch.rand_like(ids, dtype=torch.float32, requires_grad=True)
    rng = SeedGenerator(19, x.device)

    def bank(n: int, k: int) -> NativeMXFP8Weight | NativeNVFP4Weight:
        weight = torch.randn(4, n, k, device=x.device) * 0.02
        packed = InklingPackedWeight.quantize(weight, fmt)
        if fmt == "nvfp4":
            return NativeNVFP4Weight.prepare(packed, rounding_rng=rng, grad_rng=rng)
        return NativeMXFP8Weight.prepare(packed, grad_rng=rng)

    gate, down = bank(448, 352), bank(352, 224)
    plan = build_moe_plan(x.device, activation="softcapped_swiglu")
    seed = rng.state_dict()
    actual = run_moe(plan, x, ids, scores, gate, down)
    assert rng.state_dict() == seed
    grads = torch.autograd.grad(actual, (x, scores), dy)
    if fmt == "nvfp4":
        activation_draws = ids.numel() * (448 + 352)
        weight_draws = 4 * (448 * 352 + 352 * 224)
        assert (
            rng.state_dict()["block_offset"] == (activation_draws + weight_draws) // 16
        )
    rng.load_state_dict(seed)
    keys, order = ids.flatten().sort(stable=True)
    inverse = order.argsort()
    rows = DispatchRows.apply(x, order // 2, inverse, 2)
    ends = torch.searchsorted(keys, torch.arange(1, 5, device=x.device)).int()
    out = routed_mlp(
        rows,
        ends,
        gate,
        down,
        activation=plan.activation,
        save_preactivation=plan.save_preactivation,
    )
    expected = CombineRows.apply(out, order, inverse, scores)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        grads, torch.autograd.grad(expected, (x, scores), dy), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("fmt", "activation"), [("nvfp4", "softcapped_swiglu"), ("mxfp8", "clipped_swiglu")]
)
def test_native_quantized_gating_and_lora_with_biases(
    fmt: str, activation: str
) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp

    pytest.importorskip("quack")
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    torch.manual_seed(421)
    e, h, i, rank = 3, 256, 128, 8
    counts = [97, 0, 113]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    cu = F.pad(ends, (1, 0))
    x = torch.randn(
        sum(counts), h, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()

    def bank(n: int, k: int) -> NativeMXFP8Weight | NativeNVFP4Weight:
        weight = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16) * 0.125
        packed = InklingPackedWeight.quantize(weight, fmt)
        if fmt == "nvfp4":
            return NativeNVFP4Weight.prepare(packed, adjoint_mode="dynamic-rne")
        return NativeMXFP8Weight.prepare(packed)

    w, v = bank(2 * i, h), bank(h, i)
    factors = tuple(
        (torch.randn(s, device="cuda") * 0.1).requires_grad_()
        for s in [
            (rank, h),
            (e, i, rank),
            (rank, h),
            (e, i, rank),
            (e, rank, i),
            (h, rank),
        ]
    )
    # Clipped SwiGLU exercises the frozen projection biases used by GPT-OSS.
    train_bias = activation != "clipped_swiglu"
    gb = torch.randn(e, 2 * i, device="cuda", requires_grad=train_bias)
    db = torch.randn(e, h, device="cuda", requires_grad=train_bias)
    ga, gbank, ua, ubank, da, down_b = [t.bfloat16() for t in factors]
    # Both directions of .project are independently validated against quantized
    # operands in inkling_quant_test.py. Here exercise their composition with biases and LoRA.
    pre = w.project(x, cu)
    zparts = []
    for j, (p, rows) in enumerate(zip(pre.split(counts), x.split(counts), strict=True)):
        p = p + gb[j].bfloat16()
        g = p[:, ::2] + F.linear(F.linear(rows, ga), gbank[j])
        u = p[:, 1::2] + F.linear(F.linear(rows, ua), ubank[j])
        zparts.append(_gate(g, u, activation))
    z = torch.cat(zparts)
    out = v.project(z, cu)
    ref = torch.cat(
        [
            o + db[j].bfloat16() + F.linear(F.linear(a, da[j]), down_b)
            for j, (o, a) in enumerate(zip(out.split(counts), zparts, strict=True))
        ]
    )
    got = routed_mlp(
        x,
        ends,
        w,
        v,
        lora=factors,
        activation=activation,
        gate_up_bias=gb,
        down_bias=db,
    )
    leaves = tuple(t for t in (x, gb, db, *factors) if t.requires_grad)
    dy = torch.randn_like(x)
    for a, b in zip(
        (got, *torch.autograd.grad(got, leaves, dy)),
        (ref, *torch.autograd.grad(ref, leaves, dy)),
        strict=True,
    ):
        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert err < 0.02, err.item()
