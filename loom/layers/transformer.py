"""Shared transformer attention, routing and feed-forward layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adapter_routing import current_adapter_routing, routed_rows
from .linear import Linear, project_attention_qkv

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


class CausalAttention(nn.Module):
    cp_attention_backend: str = "auto"

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = Linear(width, width, bias=False)
        self.k_proj = Linear(width, width, bias=False)
        self.v_proj = Linear(width, width, bias=False)
        self.o_proj = Linear(width, width, bias=False)

    def forward(
        self,
        x: Tensor,
        *,
        context_parallel: ContextShard | None = None,
        packed: PackedDocuments | None = None,
    ) -> Tensor:
        batch, length, width = x.shape
        shape = (batch, length, self.heads, width // self.heads)
        projections = (self.q_proj, self.k_proj, self.v_proj)
        projected = (
            project_attention_qkv(x, projections)
            if context_parallel is not None
            else (projection(x) for projection in projections)
        )
        q, k, v = (tensor.view(shape) for tensor in projected)
        if context_parallel is None and packed is None:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            ).transpose(1, 2)
        else:
            from ..kernels.cp_attention import context_parallel_attention

            y = context_parallel_attention(
                q,
                k,
                v,
                group=context_parallel.group if context_parallel else None,
                sequence_layout=context_parallel.sequence_layout
                if context_parallel
                else "contiguous",
                sequence_lengths=context_parallel.sequence_lengths
                if context_parallel
                else None,
                packed=context_parallel.packed if context_parallel else packed,
                backend=self.cp_attention_backend,
            )
        return self.o_proj(y.reshape(batch, length, width))


def feed_forward(width: int) -> nn.Sequential:
    return nn.Sequential(
        Linear(width, 2 * width, bias=False),
        nn.GELU(),
        Linear(2 * width, width, bias=False),
    )


class TopKRouter(nn.Module):
    def __init__(
        self,
        width: int,
        num_experts: int,
        top_k: int,
        *,
        scores_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.scores_dtype = scores_dtype
        self.gate = Linear(width, num_experts, bias=False)

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        logits, indices = self.gate(rows).topk(self.top_k, dim=-1)
        return logits.float().softmax(dim=-1).to(
            self.scores_dtype or rows.dtype
        ), indices


class RoutedMLP(nn.Module):
    def __init__(self, width: int, num_experts: int, top_k: int) -> None:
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
            if tokens.numel() == 0 and current_adapter_routing() is not None:
                continue
            with routed_rows(tokens):
                values = expert(rows[tokens]) * weights[tokens, slots, None]
            output.index_add_(0, tokens, values)
        return output.view_as(x)
