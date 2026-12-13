from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from .residual import residual_attention


@pytest.mark.gpu(sm_min=90)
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
