"""Frozen expert RMSNorm preserves per-row rounding across routing changes."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from .routing.rows import ExpertOutputNorm


@pytest.mark.gpu()
@pytest.mark.parametrize("width", [224, 8192])
def test_frozen_expert_norm(width: int) -> None:
    torch.manual_seed(31)
    weight = torch.randn(4, width, device="cuda")
    norm = ExpertOutputNorm(weight, 1e-12)
    ends = torch.tensor([0, 8, 8, 19], device="cuda", dtype=torch.int32)
    x = torch.randn(19, width, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x.requires_grad_()
    dy = torch.randn(width, 19, device="cuda", dtype=x.dtype).T
    reference = torch.cat(
        [
            F.rms_norm(rows.float(), (width,), scale, norm.eps)
            for rows, scale in zip((x[:8], x[8:]), (weight[1], weight[3]), strict=True)
        ]
    ).to(x.dtype)
    y = norm(x, ends)
    dx = torch.autograd.grad(y, x, dy)[0]
    expected = torch.autograd.grad(reference, x, dy)[0]
    torch.testing.assert_close(y, reference, rtol=0.01, atol=1e-5)
    torch.testing.assert_close(dx, expected, rtol=0.01, atol=1e-5)
    alone = norm(x[:8], ends.clamp_max(8))
    assert torch.equal(y[:8], alone)
    assert torch.equal(dx[:8], torch.autograd.grad(alone, x, dy[:8])[0][:8])
    with pytest.raises(ValueError, match="one scale vector per expert"):
        norm(x[:8], ends[:2])
    with pytest.raises(ValueError, match="contiguous"):
        norm(dy, ends)
    with pytest.raises(ValueError, match="contiguous"):
        ExpertOutputNorm(weight[:1].expand_as(weight), norm.eps)(x, ends)
