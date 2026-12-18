"""Logical text FLOPs for selected attention pairs and active experts."""

from __future__ import annotations

from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import linear_flops
from loom.layers.moe import gated_moe_flops

from .checkpoint import DeepseekV41Config


def _pairs(n: int, ratio: int, limit: int) -> int:
    """Sum min(t // ratio, limit) for t in [1,n]."""
    groups = min(n // ratio, limit)
    return groups * (n + 1) - ratio * groups * (groups + 1) // 2


def flop_count(c: DeepseekV41Config, b: FlopBatch) -> FlopCount:
    total = FlopCount()
    h, d, t = c.hidden_size, c.head_dim, b.tokens
    lora = b.lora
    attn = lora.rank if lora and lora.train_attn else 0
    mlp = lora.rank if lora and lora.train_mlp else 0
    grad = b.train_base

    def dense(width: int, out: int, backward: bool = False, rows: int = t) -> FlopCount:
        return b.gemm(rows, width, out, input_grad=backward, weight_grad=False)

    def hc(backward: bool) -> FlopCount:
        return dense(c.hc_mult * h, c.hc_mult * (2 + c.hc_mult), backward) + dense(
            c.hc_mult, c.hc_mult, backward, t * h
        )

    for i in range(c.num_hidden_layers):
        if i in c.engram_layer_ids:
            total += dense(
                (c.engram_max_ngram_size - 1) * c.engram_n_heads * c.engram_head_dim,
                (c.hc_mult + 1) * h,
            )

        total += hc(grad)
        total += linear_flops(b, h, c.q_lora_rank, input_grad=grad, rank=attn)
        total += linear_flops(b, h, d, input_grad=grad, rank=attn)
        source_grad = grad
        grad = grad or bool(attn)
        total += linear_flops(
            b, c.q_lora_rank, c.num_attention_heads * d, input_grad=grad, rank=attn
        )
        ratio = c.compress_ratios[i]
        if i in c.kv_source_layer_ids:
            total += dense(h, d * ratio, source_grad)
            total += dense(d, c.index_head_dim, rows=sum(n // ratio for n in b.lengths))
        if i in c.index_source_layer_ids:
            total += dense(c.q_lora_rank, c.index_head_dim * c.index_n_heads) + dense(
                h, c.index_n_heads
            )
            budget = (
                c.candidate_topk_blocks * c.candidate_block_size
                if i > c.candidate_source_layer_id
                else max(b.lengths)
            )
            pairs = sum(_pairs(n, ratio, budget) for n in b.lengths)
            total += FlopCount(forward=2 * c.index_n_heads * c.index_head_dim * pairs)
        visible = sum(
            _pairs(n, 1, c.sliding_window)
            + (_pairs(n, ratio, c.index_topk) if ratio else 0)
            for n in b.lengths
        )
        work = 4 * visible * c.num_attention_heads * d
        total += FlopCount(
            forward=work,
            backward_activation=2 * work if grad and not b.forward_only else 0,
        )
        total += linear_flops(
            b,
            c.num_attention_heads * d // c.o_groups,
            c.o_lora_rank,
            input_grad=grad,
            rank=attn,
            rows=t * c.o_groups,
        )
        total += linear_flops(
            b, c.o_groups * c.o_lora_rank, h, input_grad=grad, rank=attn
        )
        total += hc(grad)
        mid = c.moe_intermediate_size
        total += gated_moe_flops(
            b,
            width=h,
            intermediate=mid,
            experts=c.n_routed_experts,
            top_k=c.num_experts_per_tok,
            input_grad=grad,
        )
        up = linear_flops(b, h, mid, rank=mlp, input_grad=grad)
        grad = grad or bool(mlp)
        total += up + up + linear_flops(b, mid, h, rank=mlp, input_grad=grad)
    return total + linear_flops(
        b,
        h,
        c.vocab_size,
        rows=t - len(b.lengths),
        input_grad=grad,
        rank=lora.rank if lora and lora.train_unembed else 0,
    )
