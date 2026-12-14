"""Compare the fused four-stream update to the differentiable PyTorch path."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from .mhc import hc_post, hc_pre, hc_read


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("immediate", [True, False])
def test_hc_update_and_gradients(immediate: bool) -> None:
    torch.manual_seed(132)
    width = 5120
    hidden = torch.randn(1, 35, 4, width, dtype=torch.bfloat16)
    previous = torch.rand(*hidden.shape[:-1])
    delta = torch.randn_like(hidden[..., 0, :])
    fn = torch.randn(24, 4 * width) / (4 * width) ** 0.5
    scale = torch.tensor([0.7, 1.5, 3.0])
    base = torch.randn(24)
    dy, dz = torch.randn_like(delta), torch.randn_like(delta)
    matrix_grad = torch.randn(1, 35, 4, 4)

    def run(device: str) -> tuple[Tensor, ...]:
        x, pre, update = (
            t.to(device).requires_grad_() for t in (hidden, previous, delta)
        )
        y, residual, gates, post, comb = hc_read(
            x,
            None if immediate else pre,
            fn.to(device),
            scale.to(device),
            base.to(device),
        )
        z = hc_pre(hc_post(update, residual, post, comb), gates)
        # Isolate Sinkhorn so a large direct residual cannot mask an error.
        (dcomb,) = torch.autograd.grad(
            comb, x, matrix_grad.to(device), retain_graph=True
        )
        grads = torch.autograd.grad(
            (y, z),
            (x, update) if immediate else (x, pre, update),
            (dy.to(device), dz.to(device)),
        )
        return y, gates, post, comb, z, dcomb, *grads

    for actual, ref in zip(run("cuda"), run("cpu"), strict=True):
        diff = (actual.cpu().float() - ref.float()).norm()
        tol = 0.006 if ref.dtype == torch.bfloat16 else 1e-4
        assert diff < tol * ref.float().norm()
