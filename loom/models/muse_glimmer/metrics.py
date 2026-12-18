"""Logical decoder work for Muse Glimmer's local and global attention layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loom.flops import FlopBatch, FlopCount
from loom.layers.gated_mlp import mlp_flops
from loom.layers.linear import linear_flops
from loom.layers.transformer import attention_flops

if TYPE_CHECKING:
    from transformers import MuseGlimmerTextConfig


def flop_count(c: MuseGlimmerTextConfig, batch: FlopBatch) -> FlopCount:
    width = c.hidden_size
    rank = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
    grad = batch.train_base
    total = FlopCount()
    assert c.layer_types is not None
    for kind in c.layer_types:
        attn = attention_flops(
            batch,
            width=width,
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            input_grad=grad,
            window=c.sliding_window if kind == "sliding_attention" else None,
        )
        # The output gate has its own projection and independent LoRA factors.
        attn += linear_flops(
            batch, width, c.num_attention_heads * c.head_dim, input_grad=grad, rank=rank
        )
        mlp = mlp_flops(batch, width, c.intermediate_size, bool(attn.backward))
        total += attn + mlp
        grad = bool(mlp.backward)
    return total + linear_flops(
        batch,
        width,
        c.vocab_size,
        rows=batch.tokens - len(batch.lengths),
        input_grad=grad,
        rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
    )
