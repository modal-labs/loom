"""Shortcut routing and dense adapter replay."""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.mxfp4_reference import decode_weight
from loom.layers.linear import LoRALinear
from loom.numerics import DType

from ..moe import LayerRouting
from .checkpoint import Mistral5Config
from .moe import DenseMLP, Experts, ShortcutMoE


def _initialize(bank: Experts) -> None:
    for weight in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(weight, BlockScaledTensor)
        weight.blocks.random_(0, 256)
        weight.scales.random_(119, 123)


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_shortcut_moe(bias_space: Literal["logit", "score"]) -> None:
    torch.manual_seed(421)
    c = Mistral5Config(
        hidden_size=48,
        expert_hidden_dim=64,
        expert_latent_dim=32,
        num_experts=4,
        num_experts_per_token=2,
        router_bias_space=bias_space,
    )
    layer = ShortcutMoE(c).requires_grad_(False)
    layer.gate.weight.normal_(std=0.1)
    layer.router_biases.copy_(torch.tensor([0.3, -0.2, 0.1, 0.0]))
    assert layer.experts.activation_format == DType.MXFP8
    _initialize(layer.experts)
    parts = layer.experts.checkpoint_parts("experts", "weight", "weight_scale")
    assert len(parts) == c.num_experts * 4
    assert parts["experts.0.w1.weight"].shape == (64, 16)
    assert parts["experts.0.w2.weight_scale"].shape == (32, 2)

    x, shortcut = (
        torch.randn(2, 5, c.hidden_size, requires_grad=True) for _ in range(2)
    )
    routes = LayerRouting()
    routed, dense = layer(x, shortcut, routes)
    y = routed + dense
    logits = F.linear(shortcut, layer.gate.weight)
    p = logits.sigmoid()
    keys = logits if bias_space == "logit" else p
    ids = (keys + layer.router_biases).topk(2, sorted=False).indices
    assert routes.experts is not None
    assert torch.equal(routes.experts[1], ids.flatten(0, 1))
    scores = p.gather(-1, ids)
    scores = c.routed_scale * scores / scores.sum(-1, keepdim=True)

    def projection(name: str) -> Tensor:
        codes, scales = (
            torch.stack(
                [parts[f"experts.{expert}.{name}.{suffix}"] for expert in range(4)]
            )
            for suffix in ("weight", "weight_scale")
        )
        return decode_weight(codes.unflatten(-1, (-1, 16)), scales).float()

    latent = layer.routed_expert_down_proj(shortcut)
    pre = torch.einsum("bsh,bskih->bski", latent, projection("w1")[ids])
    act = (16 * torch.tanh(pre / 16)).relu().square()
    mixture = torch.einsum("bsk,bskhi,bski->bsh", scores, projection("w2")[ids], act)
    shared = layer.shared_experts
    target = shared.w2((16 * torch.tanh(shared.w1(x) / 16)).relu().square())
    target = target + layer.routed_expert_up_proj(layer.routed_expert_norm(mixture))
    torch.testing.assert_close(y, target)
    dy = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, (x, shortcut), dy),
        torch.autograd.grad(target, (x, shortcut), dy),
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
