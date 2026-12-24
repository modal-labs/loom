from __future__ import annotations

import pytest
import torch
from torch import nn

from loom.models.base import run_layer
from loom.train import ActivationCheckpointing

from .model import SamplerRMSNorm


@pytest.mark.gpu(sm=(100, 103))
@torch.no_grad()
def test_residual_rounding_and_prefill_order() -> None:
    layer = SamplerRMSNorm(
        nn.RMSNorm(6144, eps=1e-5, dtype=torch.bfloat16, device="cuda")
    )
    layer.weight.fill_(187 / 256)
    x = torch.full((513, 6144), 166 / 256, dtype=torch.bfloat16, device="cuda")
    x[:, :3072:16] = 3200
    skip = torch.full_like(x, 1 / 512)
    plain = layer(x)
    assert torch.all(plain[:, 1] == 220 / 2**18)
    for rows in (1, 512, 513):
        y, residual = layer(x[:rows], skip[:rows])
        assert torch.equal(residual, x[:rows])
        assert torch.equal(y, plain[:rows])


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("width", [512, 2048, 6144])
def test_checkpointed_sampler_norm(width: int) -> None:
    torch.manual_seed(54)
    layer = SamplerRMSNorm(
        nn.RMSNorm(width, eps=1e-5, dtype=torch.bfloat16, device="cuda")
    )
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn(1, 131, 576 if width == 512 else width, device="cuda")
    x = x.bfloat16()[..., :width].requires_grad_()
    skip = torch.randn_like(x, requires_grad=True)
    fused = width == 6144
    args = (skip,) if fused else ()
    inputs = (x, *args, layer.weight)
    result = run_layer(ActivationCheckpointing.LAYER, layer, x, *args)
    outputs = result if fused else (result,)
    adjoints = tuple(torch.randn_like(y) for y in outputs)
    actual = torch.autograd.grad(outputs, inputs, adjoints)

    z = x + skip if fused else x
    fp = z.float()
    inv = torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-5)
    y = (fp * layer.weight.float() * inv).bfloat16()
    expected = torch.autograd.grad((y, z) if fused else (y,), inputs, adjoints)
    for a, b in zip((outputs[0], *actual), (y, *expected), strict=True):
        assert (a.float() - b.float()).norm() < 0.001 * b.float().norm()
