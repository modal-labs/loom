"""Shared adapter reductions across different MoE graph buckets."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from .grouped_linear import shared_adapter_linear


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize("stacked", [False, True])
def test_shared_adapter_live_rows(stacked: bool) -> None:
    torch.manual_seed(51)
    live, capacity, hidden, rank = 8124, 8192, 1024, 13
    x = torch.randn(
        capacity, rank, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn(capacity, hidden, device="cuda", dtype=x.dtype)
    shape = (3, hidden, rank) if stacked else (hidden, rank)
    weight = torch.randn(shape, device="cuda", requires_grad=True)

    def run(size: int) -> tuple[Tensor, ...]:
        # Padding belongs to the final slot, which has no live rows.
        cu = (
            torch.tensor([0, 3077, live, size], device=x.device, dtype=torch.int32)
            if stacked
            else None
        )
        rows = torch.tensor(live, device=x.device) if size > live else None
        data = x[:size]
        y = shared_adapter_linear(data, weight, cu, live=rows)
        if rows is not None:
            # The next forward can replace the live count before backward.
            rows.zero_()
        dx, dw = torch.autograd.grad(y, (data, weight), dy[:size])
        return y[:live], dx[:live], dw

    expected = run(live)
    # Compare each shared weight gradient with an independent FP32 product.
    intervals = [(0, 3077), (3077, live), (live, live)] if stacked else [(0, live)]
    for (start, end), dw in zip(
        intervals, expected[2].reshape(-1, hidden, rank), strict=True
    ):
        ref = dy[start:end].float().T @ x[start:end].detach().float()
        assert (dw.float() - ref).norm() <= 0.005 * ref.norm()
    torch.testing.assert_close(run(capacity), expected, rtol=0, atol=0)
