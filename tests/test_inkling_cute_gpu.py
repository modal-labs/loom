"""Validate local MoE activation families, ragged routes and LoRA gradients on Blackwell."""

import pytest
import torch
import torch.nn.functional as F

from loom.kernels.cute_moe import routed_mlp

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires SM100 or SM103",
)


def _gate(g, u, activation):
    g, u = g.float(), u.float()
    if activation == "gpt_oss":
        g = g.clamp(max=7)
        z = g * torch.sigmoid(g * 1.702) * (u.clamp(-7, 7) + 1)
    elif activation == "softcapped_swiglu":
        z = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    else:
        z = F.silu(g) * u
    return z.bfloat16()


@pytest.mark.parametrize("schedule", ["base", "adapter"])
@pytest.mark.parametrize("only_down_b", [False, True])
@pytest.mark.parametrize("activation", ["softcapped_swiglu", "gpt_oss", "swiglu"])
def test_rank_five_and_partial_gradients(schedule, only_down_b, activation):
    pytest.importorskip("quack")
    torch.manual_seed(2026)
    e, h, i, rank = 3, 256, 256, 5
    counts = [67, 0, 91]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)

    def sample(shape, train=False, dtype=torch.bfloat16):
        value = torch.randn(shape, dtype=dtype, device="cuda") * 0.0625
        return value.requires_grad_(train)

    x = sample((sum(counts), h), not only_down_b)
    w = sample((e, 2 * i, h))
    v = sample((e, h, i))
    shapes = ((rank, h), (e, i, rank), (rank, h), (e, i, rank), (e, rank, i), (h, rank))
    factors = [
        sample(s, not only_down_b or j == 5, torch.float32)
        for j, s in enumerate(shapes)
    ]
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
        schedule=schedule,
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


@pytest.mark.parametrize("activation", ["softcapped_swiglu", "gpt_oss", "swiglu"])
@pytest.mark.parametrize("biases", [False, True])
def test_trainable_expert_weights_and_biases(activation, biases):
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
        if biases:
            pre = pre + gb[j].bfloat16()
        out = F.linear(_gate(pre[:, ::2], pre[:, 1::2], activation), v[j])
        parts.append(out + db[j].bfloat16() if biases else out)
    ref = torch.cat(parts)
    actual = routed_mlp(
        x, ends, w, v, activation=activation, gate_up_bias=gb, down_bias=db
    )
    dy = torch.randn_like(x)
    leaves = (x, w, v, gb, db) if biases else (x, w, v)
    grads = torch.autograd.grad(actual, leaves, dy)
    want = torch.autograd.grad(ref, leaves, dy)
    for a, b in zip((actual, *grads), (ref, *want), strict=True):
        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert err < 0.02, err.item()


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("activation", ["softcapped_swiglu", "gpt_oss", "swiglu"])
def test_native_quantized_gating_and_lora_with_biases(fmt, activation):
    pytest.importorskip("quack")
    from loom.kernels.blockscaled_moe import NativeMXFP8Weight, NativeNVFP4Weight
    from loom.kernels.inkling_quant import InklingPackedWeight

    torch.manual_seed(421)
    e, h, i, rank = 3, 256, 128, 8
    counts = [97, 0, 113]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    cu = F.pad(ends, (1, 0))
    x = torch.randn(
        sum(counts), h, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    cls = NativeNVFP4Weight if fmt == "nvfp4" else NativeMXFP8Weight

    def bank(n, k):
        weight = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16) * 0.125
        return cls.prepare(InklingPackedWeight.quantize(weight, fmt))

    w, v = bank(2 * i, h), bank(h, i)
    factors = [
        (torch.randn(s, device="cuda") * 0.1).requires_grad_()
        for s in [
            (rank, h),
            (e, i, rank),
            (rank, h),
            (e, i, rank),
            (e, rank, i),
            (h, rank),
        ]
    ]
    gb = torch.randn(e, 2 * i, device="cuda", requires_grad=True)
    db = torch.randn(e, h, device="cuda", requires_grad=True)
    ga, gbank, ua, ubank, da, down_b = [t.bfloat16() for t in factors]
    # Both directions of .project are independently validated against quantized
    # operands in test_inkling_quant. Here exercise their composition with biases and LoRA.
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
    leaves = (x, gb, db, *factors)
    dy = torch.randn_like(x)
    for a, b in zip(
        (got, *torch.autograd.grad(got, leaves, dy)),
        (ref, *torch.autograd.grad(ref, leaves, dy)),
        strict=True,
    ):
        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert err < 0.02, err.item()
