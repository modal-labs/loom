"""DeepSeek's bias-corrected router, shared expert and MXFP4 expert bank."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.moe.router import router_projection
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.gated_mlp import gated_mlp
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..fp4 import MXFP4ExpertBank

if TYPE_CHECKING:
    from .checkpoint import DeepseekV41Config
    from .model import LayerRouting


class Router(nn.Module):
    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size)
        )
        self.bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.bias_vl = nn.Parameter(torch.empty_like(self.bias))
        self.top_k = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor

    def forward(
        self,
        x: Tensor,
        routing: LayerRouting | None = None,
        image_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        logits = router_projection(
            x, self.weight, batch_invariant=current_adapter_routing() is not None
        )
        scores = F.softplus(logits).sqrt()
        # A near tie must never change EP ownership during checkpoint replay.
        # Recompute the differentiable scores for the original expert IDs.
        if routing is not None and routing.experts is not None:
            indices = routing.experts
        else:
            with torch.no_grad():
                bias = self.bias
                if image_mask is not None:
                    bias = torch.where(image_mask.reshape(-1, 1), self.bias_vl, bias)
                indices = (scores + bias).topk(self.top_k, dim=-1).indices
            if routing is not None:
                routing.experts = indices
        chosen = scores.gather(1, indices)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, indices


class SharedExpert(nn.Module):
    def __init__(self, c: DeepseekV41Config) -> None:
        super().__init__()
        h, i = c.hidden_size, c.moe_intermediate_size
        self.w1 = nn.Linear(h, i, bias=False)
        self.w2 = nn.Linear(i, h, bias=False)
        self.w3 = nn.Linear(h, i, bias=False)
        self.save_preactivation: DType | None = None

    def forward(self, x: Tensor) -> Tensor:
        return gated_mlp(
            x,
            self.w1,
            self.w3,
            self.w2,
            activation=MoEActivation.CLAMPED_SWIGLU,
            save_preactivation=self.save_preactivation,
        )


class MoE(nn.Module):
    def __init__(
        self, c: DeepseekV41Config, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.gate = Router(c)
        self.shared_experts = SharedExpert(c)
        self.experts = MXFP4ExpertBank(
            c.hidden_size,
            c.moe_intermediate_size,
            c.n_routed_experts,
            expert_range,
            activation=MoEActivation.CLAMPED_SWIGLU,
        )

    def forward(
        self,
        x: Tensor,
        routing: LayerRouting | None = None,
        image_mask: Tensor | None = None,
    ) -> Tensor:
        rows = x.flatten(0, 1)
        weights, indices = self.gate(rows, routing, image_mask)
        shared = self.shared_experts(rows)
        return (self.experts(rows, indices, weights) + shared).view_as(x)
