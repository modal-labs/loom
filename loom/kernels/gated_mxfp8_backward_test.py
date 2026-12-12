from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="native MXFP8 comparisons require Blackwell",
)
@pytest.mark.parametrize("sum_inputs", [False, True])
@pytest.mark.parametrize(
    "activation", ["softcapped_swiglu", "swiglu", "clipped_swiglu"]
)
@pytest.mark.parametrize("stochastic", [False, True])
def test_gated_gradient_matches_separate_cast(
    activation: str, sum_inputs: bool, stochastic: bool
) -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.gated_mxfp8_backward import gated_mxfp8_backward
    from loom.kernels.moe_activation import gated_activation
    from loom.kernels.rounding_rng import SeedGenerator

    rng = torch.Generator(device="cuda").manual_seed(7423)
    rows, width = 299, 208
    pre, gate, up = (
        torch.randn(
            rows, n, generator=rng, device="cuda", dtype=torch.bfloat16
        ).requires_grad_()
        for n in (2 * width, width, width)
    )
    # An empty expert, a mid-tile handoff, and a final partial scale tile.
    cu = torch.tensor([0, 117, 117, rows], device="cuda", dtype=torch.int32)
    dy = torch.randn(width, rows, device="cuda", generator=rng, dtype=pre.dtype).T
    expected = gated_activation(pre, gate, up, activation=activation)
    lora = torch.randn_like(dy) if sum_inputs else None
    combined = dy + lora if lora is not None else dy
    dpre, dg, du = torch.autograd.grad(expected, (pre, gate, up), combined)
    rounding = None
    if stochastic:
        # Exercise high words of both the seed and the reserved counter.
        generator = SeedGenerator(0x9876543212345678, device=pre.device)
        generator.reserve(4 * (2**32 + 11))
        rounding = generator.reserve_rounding(dpre.numel())
    codes, scales = cast_mxfp8_rows(dpre, cu, rounding=rounding)

    actual = gated_mxfp8_backward(
        pre, gate, up, dy, cu, activation, grad_lora=lora, rounding=rounding
    )
    for result, ref in zip(actual, (codes, scales, dg, du), strict=True):
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="native MXFP8 comparisons require Blackwell",
)
@pytest.mark.parametrize("activation", ["clipped_swiglu", "softcapped_swiglu"])
def test_saved_preactivation_replay(activation: str) -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.gated_mxfp8_backward import gated_mxfp8_replay_backward
    from loom.kernels.moe_activation import gated_activation
    from loom.kernels.peer_activation import activate_and_save
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.numerics import DType

    rows, width = 299, 208
    rng = torch.Generator(device="cuda").manual_seed(9442)
    pre, gate, up, grad, grad_lora = (
        torch.randn(rows, n, generator=rng, device="cuda", dtype=torch.bfloat16)
        for n in (2 * width, width, width, width, width)
    )
    # Force zero blocks and both sides of the nearest-even overflow midpoint.
    pre[0] = gate[0] = up[0] = 0
    pre[0, 32], pre[0, 64] = 464, 466
    cu = torch.tensor([0, 117, 117, rows], device="cuda", dtype=torch.int32)
    reservation = SeedGenerator(1337, pre.device).reserve_rounding(pre.numel())
    expected = gated_activation(pre, gate, up, activation=activation)
    post = pre + torch.stack((gate, up), dim=-1).flatten(1)
    for dtype in (DType.BF16, DType.MXFP8):
        act, saved, scales = activate_and_save(pre, gate, up, activation, dtype)
        assert torch.equal(act, expected)
        decoded = post
        if dtype == DType.MXFP8:
            blocks = post.float().reshape(rows, -1, 32)
            mantissa, exponent = torch.frexp(blocks.abs().amax(-1))
            power = torch.where(
                mantissa == 0, -127, exponent - 9 + (mantissa > 464 / 512)
            )
            assert torch.equal(scales, power + 127)
            codes = (
                torch.ldexp(blocks, -power[..., None]).clamp(-448, 448).to(saved.dtype)
            )
            assert torch.equal(
                saved.view(torch.uint8), codes.flatten(1).view(torch.uint8)
            )
            decoded = torch.ldexp(codes.float(), power[..., None]).flatten(1).bfloat16()
        else:
            assert scales is None and torch.equal(saved, post)
        replay = gated_activation(decoded.requires_grad_(), activation=activation)
        (dpre,) = torch.autograd.grad(replay, decoded, grad + grad_lora)
        codes, sf = cast_mxfp8_rows(dpre, cu, rounding=reservation)
        scratch = grad_lora.clone()
        actual = gated_mxfp8_replay_backward(
            saved,
            scales,
            grad,
            cu,
            activation,
            grad_lora=scratch,
            rounding=reservation,
            reuse_grad_lora=True,
        )
        assert actual[-1] is scratch
        for got, ref in zip(
            actual, (codes, sf, dpre[:, ::2], dpre[:, 1::2], replay), strict=True
        ):
            assert torch.equal(
                got.view(torch.uint8), ref.contiguous().view(torch.uint8)
            )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="native stochastic E4M3 conversion requires Blackwell",
)
def test_row_cast_consumes_all_four_philox_words() -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.rounding_rng import SeedGenerator

    x = torch.full((1, 32), 1.0625, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device=x.device)
    reservation = SeedGenerator(0, x.device).reserve_rounding(x.numel())
    codes, _ = cast_mxfp8_rows(x, cu, rounding=reservation)
    # The scaled value 272 is halfway between E4M3 codes 0x78 and 0x79.
    # These four quartets come from direct PTX cvt.rs with Random123's
    # zero-key, zero-counter words 6627e8d5, e169c58d, bc57ac4c, 9b00dbd8.
    expected = bytes.fromhex("79797879 79797979 79787979 79787978")
    assert codes[0, :16].view(torch.uint8).tolist() == list(expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="native stochastic E4M3 conversion requires Blackwell",
)
def test_stochastic_swiglu_cast_probability_and_replay() -> None:
    from loom.kernels.gated_mxfp8_backward import gated_mxfp8_backward
    from loom.kernels.rounding_rng import SeedGenerator

    rows, width = 16384, 16
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    pre = torch.zeros(rows, width * 2, **opts)
    gate = torch.zeros(rows, width, **opts)
    up = torch.zeros_like(gate)
    # At gate=0 and upstream=1, dGate=up/2. The maxima 448 and 456
    # exercise both sides of the SR scale boundary.
    up[:, :5] = torch.tensor([896, 2.0625, -2.0625, 2.0**-9, -(2.0**-9)], **opts)
    up[rows // 2 :, 0] = 912
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    dy = torch.ones_like(gate)
    generator = SeedGenerator(314159, device=pre.device)
    rounding = generator.reserve_rounding(pre.numel())
    result = gated_mxfp8_backward(pre, gate, up, dy, cu, "swiglu", rounding=rounding)
    replay = gated_mxfp8_backward(pre, gate, up, dy, cu, "swiglu", rounding=rounding)
    assert torch.equal(result[0].view(torch.uint8), replay[0].view(torch.uint8))
    assert torch.equal(result[2], up * 0.5)
    assert torch.count_nonzero(result[3]) == 0
    # Each row has one scale in the blocked E8M0 layout.
    row = torch.arange(rows, device=pre.device)
    scale_offset = row // 128 * 512 + row % 32 * 16 + row % 128 // 32 * 4
    scales = result[1].view(torch.uint8).flatten()[scale_offset]
    assert (scales[: rows // 2] == 127).all()
    assert (scales[rows // 2 :] == 128).all()
    maxima = 2 * result[0].float()[rows // 2 :, 0]
    assert ((maxima == 448) | (maxima == 480)).all()
    assert (maxima == 480).float().mean().item() == pytest.approx(0.25, abs=0.025)
    codes = result[0].float()[: rows // 2, ::2]
    assert (codes[:, 0] == 448).all()
    for col, low, high, p in (
        (1, 1.0, 1.125, 0.25),
        (2, -1.0, -1.125, 0.25),
        (3, 0.0, 2.0**-9, 0.5),
        (4, -0.0, -(2.0**-9), 0.5),
    ):
        values = codes[:, col]
        assert ((values == low) | (values == high)).all()
        assert (values == high).float().mean().item() == pytest.approx(p, abs=0.025)
