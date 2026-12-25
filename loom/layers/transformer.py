"""Shared transformer attention, routing and feed-forward layers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from ..flops import FlopBatch, FlopCount
from .adapter_routing import current_adapter_routing, routed_rows
from .linear import Linear, linear_flops, project_attention_qkv

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard

    from .gqa import Attention, Rotary


def attention_flops(
    batch: FlopBatch,
    *,
    width: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    input_grad: bool,
    window: int | None = None,
) -> FlopCount:
    """Q/K/V/O projections and the two contractions over visible causal pairs."""
    rank = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    q = linear_flops(batch, width, q_width, rank=rank, input_grad=input_grad)
    kv = linear_flops(batch, width, kv_width, rank=rank, input_grad=input_grad)
    # Q, K and V share the same training target. Each contraction has
    # two input adjoints when gradients flow through the attention map.
    grad = bool(q.backward)
    pairs = 0
    for n in batch.lengths:
        visible = n if window is None else min(n, window)
        pairs += visible * (visible + 1) // 2 + (n - visible) * visible
    work = 4 * q_width * pairs
    attention = FlopCount(forward=work, backward_activation=2 * work if grad else 0)
    out = linear_flops(batch, q_width, width, rank=rank, input_grad=grad)
    return q + kv + kv + attention + out


class PreNormLayer[M: nn.Module](nn.Module):
    def __init__(
        self, attention: Attention, mlp: M, norm: Callable[[], nn.Module]
    ) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()

    def forward(
        self,
        x: Tensor,
        tables: Rotary,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), tables, packed, cp)
        return x + self.mlp(self.post_attention_layernorm(x))


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = Linear(width, width, bias=False)
        self.k_proj = Linear(width, width, bias=False)
        self.v_proj = Linear(width, width, bias=False)
        self.o_proj = Linear(width, width, bias=False)

    def flop_count(self, batch: FlopBatch, *, input_grad: bool = True) -> FlopCount:
        width = self.q_proj.in_features
        return attention_flops(
            batch,
            width=width,
            heads=self.heads,
            kv_heads=self.heads,
            head_dim=width // self.heads,
            input_grad=input_grad,
        )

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
        from ..kernels.attention.cp.causal import context_parallel_attention

        y = context_parallel_attention(
            q,
            k,
            v,
            group=context_parallel.group if context_parallel else None,
            packed=context_parallel.packed if context_parallel else packed,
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
        # Empty experts receive zero rows, so all parameters participate in backward.
        for number, expert in enumerate(self.experts):
            tokens, slots = torch.where(indices == number)
            if tokens.numel() == 0 and current_adapter_routing() is not None:
                continue
            with routed_rows(tokens):
                values = expert(rows[tokens]) * weights[tokens, slots, None]
            output.index_add_(0, tokens, values)
        return output.view_as(x)
