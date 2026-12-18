from __future__ import annotations

import pytest
import torch

from .rms_rope import rms_norm


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("rotate", [False, True])
def test_fixed_gain_before_rotary(rotate: bool) -> None:
    torch.manual_seed(325)
    x = torch.randn(2, 17, 8, 128, device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    angles = torch.randn(1, 17, 64, device=x.device).repeat(1, 1, 2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    # A BF16 gain would round to 3.875 before scaling the normalized query.
    actual = rms_norm(x, 3.87, 1e-5, rotary=(cos, sin) if rotate else None)
    y = x.float()
    expected = (y * (y.square().mean(-1, keepdim=True) + 1e-5).pow(-0.5)).to(x.dtype)
    expected = expected * 3.87
    if rotate:
        left, right = expected.chunk(2, dim=-1)
        expected = (
            expected * cos[:, :, None] + torch.cat((-right, left), -1) * sin[:, :, None]
        )
    dy = torch.randn_like(x)
    (dx,) = torch.autograd.grad(actual, x, dy)
    (reference,) = torch.autograd.grad(expected, x, dy)
    for got, want in ((actual, expected), (dx, reference)):
        assert (got.float() - want.float()).norm() < 0.001 * want.float().norm()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("train_gain", [False, True])
def test_partial_rotary_zero_centered_rms(train_gain: bool) -> None:
    torch.manual_seed(123)
    # Gated queries are strided, with only the first 64 channels rotated.
    x = torch.randn(2, 11, 9, 512, device="cuda", dtype=torch.bfloat16)[..., :256]
    x.requires_grad_()
    gain = torch.randn(256, device=x.device, requires_grad=train_gain)
    angles = torch.randn(2, 11, 32, device=x.device).repeat(1, 1, 2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    actual = rms_norm(x, gain, 1e-6, rotary=(cos, sin), zero_centered=True)
    fp32 = x.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + 1e-6)
    y = (normalized * (1 + gain)).to(x.dtype)
    left, right = y[..., :64].chunk(2, -1)
    rotated = (
        y[..., :64] * cos[:, :, None] + torch.cat((-right, left), -1) * sin[:, :, None]
    )
    expected = torch.cat((rotated, y[..., 64:]), -1)
    dy = torch.randn_like(actual)
    inputs = (x, gain) if train_gain else (x,)
    actual_grads = torch.autograd.grad(actual, inputs, dy)
    expected_grads = torch.autograd.grad(expected, inputs, dy)
    for result, reference in zip(
        (actual, *actual_grads), (expected, *expected_grads), strict=True
    ):
        # BF16 product rounding near cancellation can dominate the local error.
        diff = (result.float() - reference.float()).norm()
        assert diff < 0.001 * reference.float().norm()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("zero_centered", [False, True])
def test_rms_gain_reduction(zero_centered: bool) -> None:
    torch.manual_seed(123)
    # A non-power-of-two residual width and an uneven final reduction tile.
    x = torch.randn(
        1, 2051, 2560, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    gain = torch.randn(2560, device=x.device, dtype=x.dtype, requires_grad=True)
    actual = rms_norm(x, gain, 1e-6, zero_centered=zero_centered)
    dy = torch.randn_like(actual)
    (dg,) = torch.autograd.grad(actual, gain, dy, retain_graph=True)
    (repeat,) = torch.autograd.grad(actual, gain, dy)
    assert torch.equal(dg, repeat)
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (
        (y * (1 + gain.float())).to(x.dtype) if zero_centered else y.to(x.dtype) * gain
    )
    (reference,) = torch.autograd.grad(expected, gain, dy)
    assert (dg.float() - reference.float()).norm() < 0.001 * reference.float().norm()
