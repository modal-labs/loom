"""Two-layer dense and routed causal language model baselines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.layers import CausalAttention, RoutedMLP, feed_forward

from ..base import BenchmarkLM, _count_expert_rows

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopCount
    from loom.parallelism import ContextShard


class TinyBlock(nn.Module):
    def __init__(self, width: int, routed: bool) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attn = CausalAttention(width, heads=4)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = (
            RoutedMLP(width, num_experts=4, top_k=2) if routed else feed_forward(width)
        )

    def forward(
        self,
        x: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        x = x + self.attn(
            self.attn_norm(x), packed=packed, context_parallel=context_parallel
        )
        return x + self.mlp(self.mlp_norm(x))


class TinyLM(BenchmarkLM):
    lora_targets = ("q_proj", "v_proj")
    lora_attention_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    supports_context_parallel = True
    supports_zigzag_cp = True
    cp_attention_strategy = "all-gather"
    cp_attention_backend: str | None = None
    vocab_size = 512
    max_seq_len = 4096

    def __init__(self, routed: bool) -> None:
        super().__init__()
        width = 64
        self.token_embedding = nn.Embedding(self.vocab_size, width)
        self.position_embedding = nn.Embedding(self.max_seq_len, width)
        self.layers = nn.Sequential(TinyBlock(width, routed), TinyBlock(width, routed))
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, self.vocab_size, bias=False)
        self.lora_mlp_targets = (
            ("mlp.experts.*.0", "mlp.experts.*.2") if routed else ("mlp.0", "mlp.2")
        )

    def configure_context_parallel(self, backend: str = "auto") -> None:
        if backend not in {"auto", "torch", "fa4"}:
            raise ValueError("CP attention backend must be auto, torch or fa4")
        self.cp_attention_backend = backend
        for layer in self.layers:
            layer.attn.cp_attention_backend = backend

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        if context_parallel is not None:
            positions = context_parallel.position_ids
        elif packed is not None:
            positions = packed.position_ids
        else:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for layer in self.layers:
            x = layer(x, packed=packed, context_parallel=context_parallel)
        return self.norm(x)

    def estimate_flops(self, sequence_lengths: Sequence[int]) -> FlopCount:
        from loom.flops import tiny_model_flops

        return tiny_model_flops(self, sequence_lengths)

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        routers = [
            layer.mlp.router
            for layer in self.layers
            if isinstance(layer.mlp, RoutedMLP)
        ]
        return _count_expert_rows(
            self,
            input_ids,
            routers,
            num_experts=4,
            indices_slot=1,
            packed=packed,
            context_parallel=context_parallel,
        )
