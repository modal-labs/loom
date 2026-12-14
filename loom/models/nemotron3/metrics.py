"""Useful causal-LM work for the Nemotron 3 hybrid decoder."""

from __future__ import annotations

from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import linear_flops
from loom.layers.transformer import attention_flops

from .checkpoint import Nemotron3Config
from .mamba import mamba_flops


def flop_count(config: Nemotron3Config, batch: FlopBatch) -> FlopCount:
    width = config.hidden_size
    attn = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
    mlp = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
    grad = batch.train_base
    total = FlopCount()
    for kind in config.layers_block_type:
        if kind == "attention":
            total += attention_flops(
                batch,
                width=width,
                heads=config.num_attention_heads,
                kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                input_grad=grad,
            )
            grad = grad or bool(attn)
        elif kind == "mamba":
            total += mamba_flops(config, batch, grad)
            grad = grad or bool(attn)
        else:
            intermediate = config.intermediate_size
            if kind == "moe":
                intermediate = config.moe_shared_expert_intermediate_size
                expert_in = config.moe_latent_size or width
                expert_out = config.moe_intermediate_size
                rows = batch.tokens * config.num_experts_per_tok
                expert_grad = grad
                total += linear_flops(
                    batch, width, config.n_routed_experts, input_grad=grad
                )
                if config.moe_latent_size is not None:
                    total += linear_flops(
                        batch, width, expert_in, rank=mlp, input_grad=grad
                    )
                    expert_grad = grad or bool(mlp)
                total += linear_flops(
                    batch, expert_in, expert_out, rows=rows, input_grad=expert_grad
                )
                if mlp:
                    # Project the shared up-A on each source token before dispatch.
                    total += batch.gemm(
                        batch.tokens,
                        expert_in,
                        mlp,
                        input_grad=expert_grad,
                        weight_grad=True,
                    )
                    total += batch.gemm(
                        rows, mlp, expert_out, input_grad=True, weight_grad=True
                    )
                total += linear_flops(
                    batch,
                    expert_out,
                    expert_in,
                    rows=rows,
                    rank=mlp,
                    input_grad=expert_grad or bool(mlp),
                )
                if config.moe_latent_size is not None:
                    total += linear_flops(
                        batch,
                        expert_in,
                        width,
                        rank=mlp,
                        input_grad=expert_grad or bool(mlp),
                    )
            total += linear_flops(batch, width, intermediate, rank=mlp, input_grad=grad)
            grad = grad or bool(mlp)
            total += linear_flops(batch, intermediate, width, rank=mlp, input_grad=grad)
    return total + linear_flops(
        batch,
        width,
        config.vocab_size,
        rows=batch.tokens - len(batch.lengths),
        rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
        input_grad=grad,
    )
