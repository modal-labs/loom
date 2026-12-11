"""Shared transformer attention, routing and feed-forward layers."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .linear import Linear


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = Linear(width, width, bias=False)
        self.k_proj = Linear(width, width, bias=False)
        self.v_proj = Linear(width, width, bias=False)
        self.o_proj = Linear(width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        shape = (batch, length, self.heads, width // self.heads)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, width))


def feed_forward(width: int) -> nn.Sequential:
    return nn.Sequential(
        Linear(width, 2 * width, bias=False),
        nn.GELU(),
        Linear(2 * width, width, bias=False),
    )


class TopKRouter(nn.Module):
    def __init__(self, width: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = Linear(width, num_experts, bias=False)

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        logits, indices = self.gate(rows).topk(self.top_k, dim=-1)
        return logits.float().softmax(dim=-1).to(rows.dtype), indices


class RoutedMLP(nn.Module):
    def __init__(self, width: int, num_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(width, num_experts=num_experts, top_k=top_k)
        self.experts = nn.ModuleList(
            feed_forward(width) for _ in range(self.router.num_experts)
        )

    def forward(self, x: Tensor) -> Tensor:
        rows = x.flatten(0, 1)
        weights, indices = self.router(rows)
        output = torch.zeros_like(rows)
        # Empty experts receive zero rows, so all parameters participate in DDP backward.
        for number, expert in enumerate(self.experts):
            tokens, slots = torch.where(indices == number)
            values = expert(rows[tokens]) * weights[tokens, slots, None]
            output.index_add_(0, tokens, values)
        return output.view_as(x)
