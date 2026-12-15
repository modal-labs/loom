from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from .residual import residual_attention


@pytest.mark.gpu(sm_min=90, shared=True)
def test_residual_attention_mixed_blocks() -> None:
    torch.manual_seed(79)
    for n, heads, width in ((3, 1, 2304), (2, 4, 2304), (9, 3, 4608)):
        blocks = tuple(
            torch.randn(
                2,
                15,
                width,
                device="cuda",
                dtype=torch.bfloat16 if i < n - 1 else torch.float32,
                # The embedding block is frozen. Cross-pass messages can
                # instead come entirely from trainable residual streams.
                requires_grad=i != 0 or heads == 4,
            )
            for i in range(n)
        )
        query = torch.randn(heads, width, device="cuda")
        actual = torch.stack(residual_attention(blocks, query), dim=-2)
        x = F.rms_norm(torch.stack(blocks, dim=-2), (width,), eps=1e-6)
        expected = (x @ (query.T * width**-0.5)).mT.softmax(-1) @ x
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        grad = torch.randn_like(expected)
        active = tuple(x for x in blocks if x.requires_grad)
        for g, ref in zip(
            torch.autograd.grad(actual, active, grad),
            torch.autograd.grad(expected, active, grad),
            strict=True,
        ):
            # The final BF16 write may round either way at midpoints.
            assert (g.float() - ref.float()).norm() < 1e-3 * ref.float().norm()


@pytest.mark.gpu(sm_min=90, shared=True)
def test_residual_attention_raw_values() -> None:
    torch.manual_seed(5)
    width = 7168
    blocks = tuple(
        torch.randn(13, width, device="cuda", dtype=torch.bfloat16)
        .mul_(i + 1)
        .requires_grad_()
        for i in range(9)
    )
    query = torch.randn(1, width, device="cuda") * 0.01
    (actual,) = residual_attention(
        blocks, query, normalize_values=False, scale=1.0, eps=1e-5
    )
    x = torch.stack(blocks, dim=1).float()
    weights = (F.rms_norm(x, (width,), eps=1e-5) * query).sum(-1).softmax(-1)
    ref = (weights.unsqueeze(-1) * x).sum(1)
    assert actual.dtype == blocks[-1].dtype
    torch.testing.assert_close(actual.float(), ref, atol=2e-5, rtol=0.004)
    grad = torch.randn_like(actual)
    for dx, expected in zip(
        torch.autograd.grad(actual, blocks, grad),
        torch.autograd.grad(ref, blocks, grad),
        strict=True,
    ):
        assert (dx.float() - expected.float()).norm() < 1e-3 * expected.float().norm()
