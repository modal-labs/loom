from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch

from loom.kernels.moe.weights._testing import quantize
from loom.kernels.moe.weights.blockscaled import NativePeerWeight, prepare_weight
from loom.kernels.moe.weights.packed import PackedWeight
from loom.kernels.rounding import RoundingKey, RoundingStream
from loom.numerics import DType


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_nvfp4_scale_order_and_signed_zero(device: str) -> None:
    # Combining the two scales before multiplying by 6 would round to 9.25.
    values = torch.tensor([0x77, 0x80] * 4, device=device, dtype=torch.uint8)
    scales = torch.tensor([1.5], device=device).to(torch.float8_e4m3fn)
    outer = torch.tensor([1.0243054628372192], dtype=torch.float32, device=device)
    bank = PackedWeight(DType.NVFP4, values.view(1, 1, 8), scales.view(1, 1, 1), outer)
    actual = bank.dequantize().flatten().cpu()
    expected = torch.tensor([9.1875, 9.1875, 0.0, -0.0] * 4, dtype=torch.bfloat16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_mxfp8_scale_extremes(device: str) -> None:
    values = torch.ones(1, 1, 96, device=device).to(torch.float8_e4m3fn)
    scales = torch.tensor([[[0, 254, 255]]], dtype=torch.uint8, device=device)
    decoded = PackedWeight(DType.MXFP8, values, scales).dequantize().flatten().cpu()
    assert (decoded[:32] == 2.0**-127).all()
    assert (decoded[32:64] == 2.0**127).all()
    assert decoded[64:].isnan().all()


@pytest.mark.parametrize("shape", [(0, 2, 1), (2, 0, 1), (2, 1, 0)])
def test_mxfp4_empty_projection(shape: tuple[int, int, int]) -> None:
    values = torch.empty((*shape, 16), dtype=torch.uint8)
    scales = torch.empty(shape, dtype=torch.uint8)
    out = PackedWeight(DType.MXFP4, values, scales).dequantize()
    assert out.shape == (*shape[:2], 32 * shape[2]) and out.dtype == torch.bfloat16


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_stochastic_gradient_scale_has_room_for_both_neighbors() -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows

    # 456 is within the nearest-even overflow midpoint (464), but the upper
    # stochastic neighbor (480) requires a block scale of two.
    x = torch.full((1024, 32), 456.0, device="cuda", dtype=torch.bfloat16)
    x[:, 1::2].neg_()
    cu = torch.tensor([0, len(x)], device=x.device, dtype=torch.int32)
    nearest, old_scales = cast_mxfp8_rows(x, cu)
    assert torch.all(old_scales.view(torch.uint8)[0, :, 0, :, :, 0] == 127)
    assert torch.all(nearest.float() == x.sign() * 448)

    draws = RoundingKey(17, x.device).draws(x.numel(), RoundingStream.EXPERT_DY)
    codes, scales = cast_mxfp8_rows(x, cu, rounding=draws)
    assert torch.all(scales.view(torch.uint8)[0, :, 0, :, :, 0] == 128)
    decoded = codes.float() * 2 * x.sign()
    assert torch.all((decoded == 448) | (decoded == 480))
    assert (decoded == 480).float().mean().item() == pytest.approx(0.25, abs=0.015)


@pytest.mark.parametrize("fmt,max_rel", [("nvfp4", 0.13), ("mxfp8", 0.04)])
def test_quantize_roundtrip_preserves_rows_and_zero_experts(
    fmt: str, max_rel: float
) -> None:
    g = torch.Generator().manual_seed(84)
    weight = torch.randn(3, 8, 64, generator=g).bfloat16()
    weight[0].zero_()
    weight[2, 1::2] *= -16
    packed = quantize(weight, fmt)
    expanded = packed.dequantize()
    assert packed.device == weight.device
    assert packed.shape == weight.shape
    assert expanded.is_contiguous() and expanded.dtype == torch.bfloat16
    assert not expanded[0].any()
    assert (weight.float() - expanded.float()).norm() / weight.float().norm() < max_rel
    assert packed.storage_bytes < weight.nbytes


def test_nvfp4_rounds_halfway_to_even_codes_and_keeps_negative_zero() -> None:
    # The anchor 6 gives this block an exact total scale of one.
    values = torch.tensor(
        [
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            -6.0,
        ]
    )
    bank = quantize(values.reshape(1, 1, 16), "nvfp4")
    assert bank.values.flatten().tolist() == [
        0x20,
        0x42,
        0x64,
        0x76,
        0xA8,
        0xCA,
        0xEC,
        0xFE,
    ]


def test_mxfp8_scale_is_per_row_and_uses_nearest_finite_threshold() -> None:
    w = (
        torch.tensor([0.0, 232.0, 464.0, 465.0])[:, None]
        .expand(4, 32)
        .reshape(1, 4, 32)
    )
    p = quantize(w, "mxfp8")
    assert p.block_scales.flatten().tolist() == [0, 126, 127, 128]
    assert torch.equal(
        p.dequantize()[0, :, 0].float(), torch.tensor([0.0, 224.0, 448.0, 480.0])
    )


def test_nvfp4_rejects_incomplete_blocks() -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        quantize(torch.zeros(1, 2, 15), "nvfp4")


@pytest.mark.gpu(sm=(100, 103))
def test_native_mxfp8_ragged_forward_and_input_adjoint() -> None:
    pytest.importorskip("quack")
    from torch.nn import functional as F

    from loom.kernels.moe.peer.pipeline import stage_waves
    from loom.kernels.moe.weights.blockscaled import _weight_operand

    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(35)

    def noise(shape: Sequence[int]) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

    w = quantize(noise((3, 224, 352)), "mxfp8")
    bank = prepare_weight(w)
    x = noise((299, 352)).requires_grad_()
    dy = noise((299, 224))
    cu = torch.tensor([0, 117, 117, 299], device=device, dtype=torch.int32)
    y = bank.project(x, cu)
    # Split both active experts across waves with an empty expert between them.
    waves = stage_waves(cu, len(x), 73, torch.cuda.Stream(), lambda *_: None)
    assert torch.equal(bank.project(x.detach(), cu, waves=waves), y)
    (dx,) = torch.autograd.grad(y, (x,), dy)
    # Independent cast and explicit BF16 oracle for each directional operand.
    quant_x = quantize(x.detach()[None], "mxfp8").dequantize()[0]
    quant_dy = quantize(dy[None], "mxfp8").dequantize()[0]
    weight = w.dequantize()
    reference = quantize(weight.mT, "mxfp8")
    actual = bank.materialize_adjoint()
    assert torch.equal(
        actual.qdata.mT.view(torch.uint8), reference.values.view(torch.uint8)
    )
    assert torch.equal(
        actual.scale.view(torch.uint8),
        _weight_operand(reference).scale.view(torch.uint8),
    )
    adjoint = reference.dequantize()
    expected = (
        F.grouped_mm(quant_x, weight.mT, offs=cu[1:]),
        F.grouped_mm(quant_dy, adjoint.mT, offs=cu[1:]),
    )
    for result, ref in zip((y, dx), expected, strict=True):
        assert (result.float() - ref.float()).norm() / ref.float().norm() < 0.005


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_adjoint_partial_tiles_and_nonfinite_values() -> None:
    pytest.importorskip("quack")
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    # Five 32-column blocks leave a half-warp tail. 2 * 2**127 overflows.
    with torch.device("cuda"):
        q = torch.full((3, 160, 160), 0x40, dtype=torch.uint8)  # E4M3 2.0
        sf = torch.tensor([0, 127, 128, 254, 255], dtype=torch.uint8).repeat(3, 160, 1)
        q[2, 159, 95] = 0x7F  # One NaN poisons only its transposed block scale.
        cu = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
        codes = torch.tensor([0x40, 0x78, 0x78, 0x7F, 0x7F], dtype=torch.uint8)
        scales = torch.tensor([0, 120, 121, 247, 255], dtype=torch.uint8)

    w = PackedWeight(DType.MXFP8, q.view(torch.float8_e4m3fn), sf)
    actual = prepare_weight(w).materialize_adjoint(cu=cu)
    expected = codes.repeat_interleave(32).repeat(2, 160, 1)
    expected[1, 159, 95] = 0x7F
    blocks = scales.repeat_interleave(32)[:, None].repeat(2, 1, 5)
    blocks[1, 95, 4] = 255
    assert torch.equal(actual.qdata.view(torch.uint8)[::2], expected)
    assert torch.equal(
        actual.scale.view(torch.uint8)[::2], pack_scale_2d_to_blocked_contig(blocks)
    )


def nvfp4_activation_reference(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return codes, block scales, unscaled values and per-token outer scales."""
    x = x.detach().float()
    grid = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    edges = (grid[:-1] + grid[1:]) * 0.5
    blocks = x.reshape(x.size(0), -1, 16)
    block_max = blocks.abs().amax(dim=2)
    amax = block_max.amax(dim=1, keepdim=True)
    largest = torch.finfo(torch.float32).max
    encoder = torch.div(1536.0, amax).clamp(max=largest)
    decoder = encoder.reciprocal()
    outer = amax * (1.0 / 1536.0)
    candidates = []
    for inverse_bound in [1.0 / 6.0, 0.25]:
        scale = (block_max * (encoder * inverse_bound)).clamp(max=448)
        scale = scale.to(torch.float8_e4m3fn).float()
        inv = (scale * decoder).reciprocal().clamp(max=largest)
        scaled = blocks * inv.unsqueeze(2)
        magnitude = scaled.abs()
        code = torch.bucketize(magnitude, edges)
        for midpoint in (0.75, 1.75, 3.5):
            code += magnitude == midpoint
        levels = torch.copysign(grid[code], scaled)
        reconstructed = levels * scale.unsqueeze(2)
        error = (reconstructed * outer.unsqueeze(2) - blocks).abs()
        while error.size(-1) > 1:
            error = error[..., ::2] + error[..., 1::2]
        code = code.to(torch.uint8) | scaled.signbit().to(torch.uint8) << 3
        candidates.append((code, scale, reconstructed, error))
    six, four = candidates
    use_four = four[-1] < six[-1]
    code = torch.where(use_four, four[0], six[0])
    return (
        (code[..., ::2] | code[..., 1::2] << 4).flatten(1),
        torch.where(use_four.squeeze(-1), four[1], six[1]).to(torch.float8_e4m3fn),
        torch.where(use_four, four[2], six[2]).flatten(1),
        outer,
    )


@pytest.mark.gpu(sm=(100, 103))
def test_native_nvfp4_ragged_both_directions() -> None:
    from torch.nn import functional as F

    from loom.kernels.blockscaled_cast import cast_nvfp4_rows

    pytest.importorskip("quack")
    rng = torch.Generator(device="cuda").manual_seed(1999)

    def noise(shape: Sequence[int]) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    weight = quantize(noise((3, 224, 352)), "nvfp4")
    assert weight.expert_scales is not None
    cu = torch.tensor([0, 117, 117, 299], dtype=torch.int32, device="cuda")
    x = noise((299, 352))
    x[0] = 0
    x.requires_grad_()
    dy = noise((299, 224))
    q, scale, combined = cast_nvfp4_rows(x, cu, weight.expert_scales)
    rq, rs, unscaled_x, outer = nvfp4_activation_reference(x)
    assert torch.equal(q.view(torch.uint8), rq)
    row = torch.arange(x.size(0), device="cuda")
    experts = torch.bucketize(row, cu[1:].long(), right=True)
    start = cu[experts]
    pm = (start // 128 + experts) * 128 + row - start
    g = torch.arange(x.size(1) // 16, device="cuda")
    physical = ((pm[:, None] // 128) * scale.size(2) + g // 4) * 512
    physical += (pm % 32)[:, None] * 16 + (pm % 128 // 32)[:, None] * 4 + g % 4
    assert torch.equal(
        scale.view(torch.uint8).flatten()[physical], rs.view(torch.uint8)
    )
    torch.testing.assert_close(
        combined, outer[:, 0] * weight.expert_scales[experts], rtol=0, atol=0
    )

    bank = prepare_weight(weight)
    y = bank.project(x, cu)
    (dx,) = torch.autograd.grad(y, (x,), dy)
    # E2M1 * E4M3 products fit exactly in BF16 up to the omitted outer scale.
    nominal_w = PackedWeight(
        DType.NVFP4,
        weight.values,
        weight.block_scales,
        torch.ones_like(weight.expert_scales),
    ).dequantize()
    accum = torch.cat(
        [
            unscaled_x[:117].float() @ nominal_w[0].float().T,
            unscaled_x[117:].float() @ nominal_w[2].float().T,
        ]
    )
    expected = (accum * combined.unsqueeze(1)).bfloat16()
    # Native dX consumes separately quantized MXFP8 gradient and transpose.
    qt = quantize(weight.dequantize().mT, "mxfp8").dequantize()
    qdy = quantize(dy[None], "mxfp8").dequantize()[0]
    expected_dx = F.grouped_mm(qdy, qt.mT, offs=cu[1:])
    for result, ref in ((y, expected), (dx, expected_dx)):
        assert (result.float() - ref.float()).norm() / ref.float().norm() < 0.001


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_dynamic_weight_backward_storage_and_cuda_graph_replay(fmt: str) -> None:
    pytest.importorskip("quack")

    torch.manual_seed(1703)
    device = torch.device("cuda", torch.cuda.current_device())
    w = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16)
    packed = quantize(w, fmt)
    bank = prepare_weight(packed, grad_key=RoundingKey(137, device))
    assert bank.forward_operand.qdata.data_ptr() == packed.values.data_ptr()
    # This geometry has no scale-tile padding.
    assert bank.storage_bytes == packed.storage_bytes

    x = torch.randn(128, 256, dtype=w.dtype, device=device, requires_grad=True)
    dy = torch.randn(128, 128, dtype=w.dtype, device=device)
    cu = torch.tensor([0, 63, 128], dtype=torch.int32, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        # Warm up autograd and the GEMMs on the stream used for capture.
        y = bank.project(x, cu)
        expected = torch.autograd.grad(y, x, dy)[0]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dx = torch.autograd.grad(bank.project(x, cu), x, dy)[0]
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(dx, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("with_delta", [False, True])
@pytest.mark.parametrize(
    "activation", ["softcapped_swiglu", "swiglu", "clipped_swiglu"]
)
def test_fused_gates_and_adjoint_at_saturation(
    with_delta: bool, activation: str
) -> None:
    from loom.kernels.activation.gated import gated_activation

    # Includes both sigmoid tails, each zero crossing, and odd token counts.
    pre = torch.linspace(-70, 70, 51 * 128, device="cuda").reshape(51, 128)
    pre[0, :8] = pre.new_tensor(
        [-7.0, 7.0, 7.0, -7.0, 7.03125, 7.03125, -7.03125, -7.03125]
    )
    pre = pre.to(torch.bfloat16).requires_grad_()
    g, u = pre[:, ::2], pre[:, 1::2]
    deltas = ()
    if with_delta:
        deltas = (
            torch.full_like(
                g, 0.125, memory_format=torch.contiguous_format, requires_grad=True
            ),
            torch.full_like(
                u, -0.25, memory_format=torch.contiguous_format, requires_grad=True
            ),
        )
        g, u = g + deltas[0], u + deltas[1]
    g, u = g.float(), u.float()
    if activation == "softcapped_swiglu":
        reference = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    elif activation == "clipped_swiglu":
        g = g.clamp(max=7)
        reference = g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1)
    else:
        reference = torch.nn.functional.silu(g) * u
    reference = reference.bfloat16()
    fused = gated_activation(pre, *deltas, activation=activation)
    dy = torch.ones_like(fused)
    actual_dx = torch.autograd.grad(fused, (pre, *deltas), dy)
    expected_dx = torch.autograd.grad(reference, (pre, *deltas), dy)
    torch.testing.assert_close(fused, reference, rtol=0.008, atol=1e-8)
    for actual, expected in zip(actual_dx, expected_dx, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.009, atol=1e-5)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    "activation", ["softcapped_swiglu", "swiglu", "clipped_swiglu"]
)
def test_gated_nvfp4_matches_separate_activation_and_cast(activation: str) -> None:
    from loom.kernels.activation.gated import _GatedNVFP4, gated_activation
    from loom.kernels.blockscaled_cast import cast_nvfp4_rows

    rng = torch.Generator(device="cuda").manual_seed(927)
    m, k = 299, 352
    pre, gate, up = (
        torch.randn(
            m, width, device="cuda", dtype=torch.bfloat16, generator=rng
        ).requires_grad_()
        for width in (2 * k, k, k)
    )
    cu = torch.tensor([0, 117, 117, m], device="cuda", dtype=torch.int32)
    expert_scales = torch.tensor([0.75, 1.25, 0.25], device="cuda")
    expected = gated_activation(pre, gate, up, activation=activation)
    packed = cast_nvfp4_rows(expected, cu, expert_scales)
    actual, q, scales, outer = _GatedNVFP4.apply(
        pre, gate, up, activation, cu, expert_scales
    )
    assert torch.equal(actual, expected)
    assert torch.equal(q.view(torch.uint8), packed[0].view(torch.uint8))
    # The non-multiple-of-four K scale tail is zero-initialized in both operands.
    assert torch.equal(scales.view(torch.uint8), packed[1].view(torch.uint8))
    assert torch.equal(outer, packed[2])
    grad = torch.randn_like(actual)
    leaves = (pre, gate, up)
    for a, b in zip(
        torch.autograd.grad(actual, leaves, grad),
        torch.autograd.grad(expected, leaves, grad),
        strict=True,
    ):
        assert torch.equal(a, b)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_native_shared_lora_precomputed_input(fmt: str) -> None:
    from torch.nn import functional as F

    from loom.kernels.moe.cute_mlp import routed_mlp

    pytest.importorskip("quack")
    rng = torch.Generator(device="cuda").manual_seed(6765)
    e, h, i, r, m = 3, 384, 256, 7, 299

    def noise(
        shape: Sequence[int], dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=dtype, generator=rng)

    def bank(n: int, k: int) -> NativePeerWeight:
        packed = quantize(noise((e, n, k)) / k**0.5, fmt)
        return prepare_weight(packed)

    gate, down = bank(2 * i, h), bank(h, i)
    x = noise((m, h)).requires_grad_()
    # Join dX on the caller before AccumulateGrad, as in MoE graph capture.
    rows = x.view_as(x)
    ends = torch.tensor([117, 117, 299], device="cuda", dtype=torch.int32)
    lora = tuple(
        (noise(s, torch.float32) / s[-1] ** 0.5).requires_grad_()
        for s in [(r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r)]
    )
    dy = noise(x.shape)

    def run(
        shared_reduced: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        y = routed_mlp(
            rows,
            ends,
            gate,
            down,
            lora=lora,
            activation="softcapped_swiglu",
            shared_reduced=shared_reduced,
        )
        return (y.detach(), *torch.autograd.grad(y, (x, *lora), dy))

    ref = run()
    shared = F.linear(rows, torch.cat((lora[0], lora[2])).bfloat16())
    external = run(shared_reduced=shared)
    for actual, expected in zip(external, ref, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
