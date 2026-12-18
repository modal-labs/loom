"""Compare the fused four-stream update to the differentiable PyTorch path."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.engine import _deterministic_training

from .mhc import hc_post, hc_pre, hc_read


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "immediate,trainable", [(True, True), (True, False), (False, False)]
)
def test_hc_update_and_gradients(immediate: bool, trainable: bool) -> None:
    torch.manual_seed(132)
    width = 4096 if trainable else 5120
    hidden = torch.randn(1, 35, 4, width, dtype=torch.bfloat16)
    previous = torch.rand(*hidden.shape[:-1])
    delta = torch.randn_like(hidden[..., 0, :])
    fn = torch.randn(24, 4 * width) / (4 * width) ** 0.5
    scale = torch.tensor([0.7, 1.5, 3.0])
    if trainable:
        fn = fn.bfloat16()
        scale[0] = 0  # The gain gradient must still be defined here.
    base = torch.randn(24)
    dy, dz = torch.randn_like(delta), torch.randn_like(delta)
    matrix_grad = torch.randn(1, 35, 4, 4)

    def run(device: str, saved_streams: Tensor | None = None) -> tuple[Tensor, ...]:
        x, pre, update = (
            t.to(device).requires_grad_() for t in (hidden, previous, delta)
        )
        params = (
            fn.to(device).requires_grad_(trainable),
            scale.to(device).requires_grad_(trainable),
            base.to(device).requires_grad_(trainable),
        )
        y, residual, gates, post, comb = hc_read(x, None if immediate else pre, *params)
        streams = hc_post(update, residual, post, comb)
        z = hc_pre(streams, gates)
        grad_target = z
        if saved_streams is not None:
            # The gate gradient reads the BF16 streams saved by hc_pre. Tiny
            # projection differences can round them differently on CPU. Check
            # both forward outputs independently, then differentiate at the
            # same rounded values while preserving the path through hc_post.
            matched = streams.clone()
            with torch.no_grad():
                matched.copy_(saved_streams)
            grad_target = hc_pre(matched, gates)
        # Isolate Sinkhorn so a large direct residual cannot mask an error.
        (dcomb,) = torch.autograd.grad(
            comb, x, matrix_grad.to(device), retain_graph=True
        )
        inputs = (x, update) if immediate else (x, pre, update)
        if trainable:
            inputs += params
        grads = torch.autograd.grad(
            (y, grad_target), inputs, (dy.to(device), dz.to(device))
        )
        return streams, y, gates, post, comb, z, dcomb, *grads

    with _deterministic_training():
        result = run("cuda")
        if trainable:
            torch.testing.assert_close(run("cuda"), result, atol=0, rtol=0)
    saved_streams = result[0].detach().cpu() if trainable else None
    for actual, ref in zip(result, run("cpu", saved_streams), strict=True):
        diff = (actual.cpu().float() - ref.float()).norm()
        tol = 0.006 if ref.dtype == torch.bfloat16 else 1e-4
        assert diff < tol * ref.float().norm()
