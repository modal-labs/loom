"""Validate local MoE activation families, ragged routes and LoRA gradients on Blackwell."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
import torch.nn.functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.blockscaled import NativePeerWeight, prepare_weight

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
    from loom.block_scaled_tensor import BlockScaledTensor
    from loom.kernels.moe.cute_mlp import routed_mlp
    from loom.kernels.moe.routing.rows import CombineRows, DispatchRows
    from loom.kernels.rounding import RoundingKey
    from loom.layers import MoEGradKeys, build_moe_plan, run_moe
    from loom.layers.moe import _project_source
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
        x.device,
        weight_format=DType.MXFP8 if mxfp8 else DType.BF16,
        save_preactivation=DType.MXFP8,
    )
    key = RoundingKey(33, x.device)
    grad_keys = MoEGradKeys(gate_up=key.site("gate"), down=key.site("down"))
    if mxfp8:
        gate.grad_dtype = down.grad_dtype = torch.float32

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
        weight_format=plan.weight_format,
        grad_keys=grad_keys if mxfp8 else MoEGradKeys(),
    )
    reference = CombineRows.apply(rows, order, inverse, scores)
    leaves = (x, scores, *trainable)
    expected = torch.autograd.grad(reference, leaves, dy)
    if mxfp8:
        # Sharding can leave only one projection eligible for packed storage.
        down = BlockScaledTensor.quantize(
            down.detach(), DType.MXFP8, block_shape=(32, 32)
        ).requires_grad_()
        leaves = x, scores, gate, down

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
        # Supplying rounding keys must leave BF16 projections unchanged.
        actual = run_moe(
            plan, x, ids, scores, gate, down, lora=lora, grad_keys=grad_keys
        )
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, leaves, dy), expected, rtol=0, atol=0
    )
    if lora is not None:
        # Saving MXFP8 may change gradients, but must preserve the BF16 forward.
        plan.save_preactivation = None

        def unsaved_grads() -> tuple[torch.Tensor, ...]:
            out = run_moe(plan, x, ids, scores, gate, down, lora=lora)
            assert torch.equal(out.view(torch.uint8), actual.view(torch.uint8))
            return torch.autograd.grad(out, leaves, dy)

        for a, b in zip(unsaved_grads(), unsaved_grads(), strict=True):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_local_packed_dispatch_matches_expanded_rows(fmt: str) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp
    from loom.kernels.moe.routing.rows import CombineRows, DispatchRows
    from loom.kernels.rounding import RoundingKey
    from loom.layers.moe import build_moe_plan, run_moe

    torch.manual_seed(50)
    x = torch.randn(149, 352, dtype=torch.bfloat16, device="cuda")
    x[0] = 0
    x.requires_grad_()
    dy = torch.randn_like(x)
    ids = torch.rand(149, 3, device=x.device).topk(2).indices
    scores = torch.rand_like(ids, dtype=torch.float32, requires_grad=True)
    key = RoundingKey(19, x.device)

    def bank(name: str, n: int, k: int) -> NativePeerWeight:
        weight = torch.randn(4, n, k, device=x.device) * 0.02
        packed = BlockScaledTensor.quantize(weight, fmt)
        site = key.site(name)
        return prepare_weight(packed, grad_key=site)

    gate, down = bank("gate", 448, 352), bank("down", 352, 224)
    plan = build_moe_plan(x.device, activation="softcapped_swiglu")
    actual = run_moe(plan, x, ids, scores, gate, down)
    grads = torch.autograd.grad(actual, (x, scores), dy)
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

    torch.manual_seed(421)
    e, h, i, rank = 3, 256, 128, 8
    counts = [97, 0, 113]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    cu = F.pad(ends, (1, 0))
    x = torch.randn(
        sum(counts), h, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()

    def bank(n: int, k: int) -> NativePeerWeight:
        weight = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16) * 0.125
        packed = BlockScaledTensor.quantize(weight, fmt)
        return prepare_weight(packed)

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
    # operands in packed_test.py. Here exercise their composition with biases and LoRA.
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


@pytest.mark.parametrize("activation", ["clamped_relu2", "swiglu"])
def test_lora_preactivation(activation: str) -> None:
    from loom.kernels.moe.recompute import expert_activation
    from loom.numerics import DType

    torch.manual_seed(314)
    pre = torch.randn(133, 224, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Removing projection padding leaves a strided view for each adapter.
    def residual(width: int) -> torch.Tensor:
        return pre.new_empty(133, width + 8).normal_()[:, :width].requires_grad_()

    gate, up = (
        (None, residual(224))
        if activation == "clamped_relu2"
        else (residual(112), residual(112))
    )
    inputs = (pre, up) if gate is None else (pre, gate, up)
    grad = torch.randn_like(up)
    for save in (DType.MXFP8, DType.BF16, None):
        delta = up if gate is None else torch.stack((gate, up), dim=-1).flatten(1)
        want, _ = expert_activation(pre + delta, activation, save)
        got, _ = expert_activation(pre, activation, save, deltas=(gate, up))
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        ref = torch.autograd.grad(want, inputs, grad)
        actual = torch.autograd.grad(got, inputs, grad)
        for a, b in zip(actual, ref, strict=True):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
