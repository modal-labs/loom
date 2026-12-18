"""Logical training work for the GDP, sparse MQA and shortcut expert paths."""

from __future__ import annotations

from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import linear_flops
from loom.layers.moe import gated_moe_flops

from .attention import attention_flops
from .checkpoint import Mistral5Config
from .gdp import gdp_flops


def flop_count(c: Mistral5Config, b: FlopBatch) -> FlopCount:
    h, d = c.hidden_size, c.expert_latent_dim
    attn = b.lora.rank if b.lora and b.lora.train_attn else 0
    mlp = b.lora.rank if b.lora and b.lora.train_mlp else 0
    grad = b.train_base
    total = FlopCount()
    for _, pattern in c.blocks:
        shortcut_grad = grad
        mixer = gdp_flops if pattern[0] == "M" else attention_flops
        total += mixer(b, c, grad, attn)
        grad = grad or bool(attn)
        if len(pattern) == 1:
            continue
        mid = c.intermediate_size
        if pattern[1] == "E":
            mid = c.expert_hidden_dim
            total += linear_flops(b, h, d, input_grad=shortcut_grad, rank=mlp)
            total += gated_moe_flops(
                b,
                width=d,
                router_width=h,
                intermediate=mid,
                experts=c.num_experts,
                top_k=c.num_experts_per_token,
                input_grad=shortcut_grad or bool(mlp),
                gated=False,
                expert_lora=False,
            )
            total += linear_flops(
                b, d, h, input_grad=shortcut_grad or bool(mlp), rank=mlp
            )
        total += linear_flops(b, h, mid, input_grad=grad, rank=mlp)
        grad = grad or bool(mlp)
        total += linear_flops(b, mid, h, input_grad=grad, rank=mlp)
    return total + linear_flops(
        b,
        h,
        c.vocab_size,
        rows=b.tokens - len(b.lengths),
        input_grad=grad,
        rank=b.lora.rank if b.lora and b.lora.train_unembed else 0,
    )
