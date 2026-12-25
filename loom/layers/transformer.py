"""Shared pre-norm transformer layer and attention FLOP accounting."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from torch import Tensor, nn

from ..flops import FlopBatch, FlopCount
from .linear import linear_flops

if TYPE_CHECKING:
    from .context import TokenLayout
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

    def forward(self, x: Tensor, tables: Rotary, layout: TokenLayout) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), tables, layout)
        return x + self.mlp(self.post_attention_layernorm(x))
