from __future__ import annotations

import pytest
import torch

from .rms_rope import frozen_rms_norm


@pytest.mark.gpu(sm_min=90)
def test_partial_rotary_zero_centered_rms() -> None:
    torch.manual_seed(123)
    # Gated queries are strided, with only the first 64 channels rotated.
    x = torch.randn(2, 11, 9, 512, device="cuda", dtype=torch.bfloat16)[..., :256]
    x.requires_grad_()
    gain = torch.randn(256, device=x.device)
    angles = torch.randn(2, 11, 32, device=x.device).repeat(1, 1, 2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    actual = frozen_rms_norm(x, gain, 1e-6, rotary=(cos, sin), zero_centered=True)
    fp32 = x.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + 1e-6)
    y = (normalized * (1 + gain)).to(x.dtype)
    left, right = y[..., :64].chunk(2, -1)
    rotated = (
        y[..., :64] * cos[:, :, None] + torch.cat((-right, left), -1) * sin[:, :, None]
    )
    expected = torch.cat((rotated, y[..., 64:]), -1)
    dy = torch.randn_like(actual)
    for result, reference in (
        (actual, expected),
        (
            torch.autograd.grad(actual, x, dy)[0],
            torch.autograd.grad(expected, x, dy)[0],
        ),
    ):
        # BF16 product rounding near cancellation can dominate the local error.
        diff = (result.float() - reference.float()).norm()
        assert diff < 0.001 * reference.float().norm()
