"""Logical FLOPs for the KDA, MLA and latent MoE paths."""

from __future__ import annotations

from loom.flops import FlopBatch, FlopCount
from loom.layers.kda import kda_flops
from loom.layers.linear import linear_flops
from loom.layers.mla import mla_flops
from loom.layers.moe import gated_moe_flops

from .checkpoint import KimiConfig


def flop_count(c: KimiConfig, b: FlopBatch, *, shared_outer: bool = True) -> FlopCount:
    h, d = c.hidden_size, c.routed_expert_hidden_size
    attn = b.lora.rank if b.lora and b.lora.train_attn else 0
    mlp = b.lora.rank if b.lora and b.lora.train_mlp else 0
    grad = b.train_base
    total = FlopCount()
    blocks = 0

    def read() -> FlopCount:
        # Per-block score projections and the weighted sum of raw values.
        return b.gemm(
            b.tokens * (blocks + 1), h, 1, input_grad=grad, weight_grad=False
        ) + b.gemm(b.tokens, h * (blocks + 1), 1, input_grad=grad, weight_grad=grad)

    for i in range(c.num_hidden_layers):
        if blocks:
            total += read()
        if i % c.attn_res_block_size == 0:
            blocks += 1
        if i in c.mla_layers:
            total += mla_flops(b, c, i, grad, attn)
        else:
            total += kda_flops(b, c, grad, attn)
        grad = grad or bool(attn)
        total += read()
        mid = c.intermediate_size
        if i:
            mid = c.moe_intermediate_size * c.num_shared_experts
            total += linear_flops(b, h, d, input_grad=grad)
            total += gated_moe_flops(
                b,
                width=d,
                router_width=h,
                intermediate=c.moe_intermediate_size,
                experts=c.num_experts,
                top_k=c.num_experts_per_token,
                shared_outer=shared_outer,
                input_grad=grad,
            )
            total += linear_flops(b, d, h, input_grad=grad or bool(mlp))
        up = linear_flops(b, h, mid, input_grad=grad, rank=mlp)
        grad = grad or bool(mlp)
        total += up + up + linear_flops(b, mid, h, input_grad=grad, rank=mlp)
    total += read()
    return total + linear_flops(
        b,
        h,
        c.vocab_size,
        rows=b.tokens - len(b.lengths),
        input_grad=grad,
        rank=b.lora.rank if b.lora and b.lora.train_unembed else 0,
    )
