"""Shortcut routing and dense adapter replay."""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from torch import Tensor

from loom.layers.linear import LoRALinear
from loom.numerics import DType

from ..moe import LayerRouting
from .checkpoint import Mistral5Config
from .moe import DenseMLP, Router


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_shortcut_router(bias_space: Literal["logit", "score"]) -> None:
    torch.manual_seed(421)
    config = Mistral5Config(
        hidden_size=48,
        num_experts=4,
        num_experts_per_token=2,
        router_bias_space=bias_space,
    )
    gate = Router(config).requires_grad_(False)
    gate.weight.normal_(std=0.1)
    x = torch.randn(10, 48, requires_grad=True)
    bias = torch.tensor([0.3, -0.2, 0.1, 0.0])
    routes = LayerRouting()
    scores, ids = gate(x, bias, routes)

    # Selection uses the biased keys, mixing uses unbiased sigmoid scores.
    logits = x @ gate.weight.T
    keys = logits if bias_space == "logit" else logits.sigmoid()
    assert torch.equal(ids, (keys + bias).topk(2, sorted=False).indices)
    chosen = logits.sigmoid().gather(1, ids)
    expected = config.routed_scale * chosen / chosen.sum(-1, keepdim=True)
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(gate(x, -bias, routes), (scores, ids), rtol=0, atol=0)
    dy = torch.randn_like(scores)
    torch.testing.assert_close(
        torch.autograd.grad(scores, x, dy), torch.autograd.grad(expected, x, dy)
    )


@pytest.mark.gpu(sm=(100, 103))
def test_dense_down_adapter_replays_clamped_relu2() -> None:
    torch.manual_seed(314)
    mlp = DenseMLP(128, 512).cuda().bfloat16().requires_grad_(False)
    down = LoRALinear(mlp.w2, rank=16)
    torch.nn.init.normal_(down.lora_B.weight, std=0.02)
    mlp.set_submodule("w2", down)
    x = torch.randn(133, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (x, down.lora_A.weight, down.lora_B.weight)
    target = down((16 * torch.tanh(mlp.w1(x).float() / 16)).relu().square().bfloat16())
    grads = torch.autograd.grad(target, leaves, dy)
    for dtype, tolerance in ((DType.BF16, 0.015), (DType.MXFP8, 0.075)):
        mlp.save_preactivation = dtype
        saved = []

        def pack(tensor: Tensor) -> Tensor:
            if tensor.shape == (133, 512):
                saved.append(tensor.dtype)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = mlp(x)
        assert saved == [torch.bfloat16 if dtype == DType.BF16 else torch.float8_e4m3fn]
        assert (y - target).float().norm() < 0.01 * target.float().norm()
        for got, want in zip(torch.autograd.grad(y, leaves, dy), grads, strict=True):
            assert (got - want).float().norm() < tolerance * want.float().norm()
