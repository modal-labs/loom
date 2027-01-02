"""Mistral 5 feed-forward layers and shortcut routing."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from loom.kernels.activation.relu2 import ReLU2Mode, relu2
from loom.kernels.moe.routing.router import sigmoid_topk
from loom.layers.linear import Linear, bf16_adapters
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank, LayerRouting
from .checkpoint import Mistral5Config


class DenseMLP(nn.Module):
    """The shared expert and dense layers square the FP32 clamp directly."""

    save_preactivation: DType | None = None

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.w1 = Linear(hidden, intermediate)
        self.w2 = Linear(intermediate, hidden)

    def forward(self, x: Tensor) -> Tensor:
        pre = self.w1(x).reshape(-1, self.w1.out_features)
        factors = bf16_adapters(self.w2, pre.size(0)) if pre.is_cuda else None
        act, low = relu2(
            pre,
            self.save_preactivation,
            mode=ReLU2Mode.TANH,
            down_a=factors.a if factors else None,
            ends=factors.ends if factors else None,
        )
        if factors is None:
            return self.w2(act).view_as(x)
        assert low is not None
        return factors.project(act, low).view_as(x)


class Router(nn.Module):
    """The load-balancing bias influences selection, never mixture weights."""

    def __init__(self, c: Mistral5Config) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.num_experts, c.hidden_size))
        self.top_k = c.num_experts_per_token
        self.scale = c.routed_scale
        self.bias_on_logits = c.router_bias_space == "logit"

    def forward(
        self, x: Tensor, bias: Tensor, routes: LayerRouting | None
    ) -> tuple[Tensor, Tensor]:
        cached = routes.experts if routes is not None else None
        result = sigmoid_topk(
            x, self.weight, bias, self.top_k, cached, bias_on_logits=self.bias_on_logits
        )
        chosen, ids = result.chosen, result.ids
        if routes is not None and cached is None:
            routes.experts = (chosen.detach(), ids)
        return chosen / chosen.sum(-1, keepdim=True) * self.scale, ids


class ShortcutMoE(nn.Module):
    def __init__(
        self, c: Mistral5Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        h, d = c.hidden_size, c.expert_latent_dim
        self.gate = Router(c)
        self.router_biases = nn.Parameter(
            torch.zeros(c.num_experts, dtype=torch.float32)
        )
        self.routed_expert_down_proj = Linear(h, d)
        self.experts = ExpertBank(
            d,
            c.expert_hidden_dim,
            c.num_experts,
            expert_range,
            activation=MoEActivation.CLAMPED_RELU2,
            weight_format=DType.MXFP4,
            activation_format=DType.MXFP8,
        )
        self.routed_expert_norm = nn.RMSNorm(d, eps=c.rms_norm_eps)
        self.routed_expert_up_proj = Linear(d, h)
        self.shared_experts = DenseMLP(h, c.expert_hidden_dim)

    def forward(
        self, x: Tensor, shortcut: Tensor, routes: LayerRouting | None = None
    ) -> tuple[Tensor, Tensor]:
        rows = shortcut.reshape(-1, shortcut.size(-1))
        weights, ids = self.gate(rows, self.router_biases, routes)
        latent = self.routed_expert_down_proj(rows)
        routed = self.experts(latent, ids, weights)
        update = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        # Accumulate both branches in FP32 inside the residual write.
        return update.view_as(x), self.shared_experts(x)
