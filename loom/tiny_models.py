"""Two-layer dense and routed causal language model baselines."""

import torch
from torch import Tensor, nn

from .layers import CausalAttention, RoutedMLP, feed_forward
from .models import BenchmarkLM, _count_expert_rows


class TinyBlock(nn.Module):
    def __init__(self, width: int, routed: bool):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attn = CausalAttention(width, heads=4)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = (
            RoutedMLP(width, num_experts=4, top_k=2) if routed else feed_forward(width)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class TinyLM(BenchmarkLM):
    lora_targets = ("q_proj", "v_proj")
    vocab_size = 512
    max_seq_len = 4096

    def __init__(self, routed: bool):
        super().__init__()
        width = 64
        self.token_embedding = nn.Embedding(self.vocab_size, width)
        self.position_embedding = nn.Embedding(self.max_seq_len, width)
        self.layers = nn.Sequential(TinyBlock(width, routed), TinyBlock(width, routed))
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, self.vocab_size, bias=False)

    def forward_hidden(self, input_ids: Tensor) -> Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        return self.norm(self.layers(x))

    def estimate_flops(self, sequence_lengths):
        from .flops import tiny_model_flops

        return tiny_model_flops(self, sequence_lengths)

    def expert_row_counts(self, input_ids: Tensor) -> Tensor:
        routers = [
            layer.mlp.router
            for layer in self.layers
            if isinstance(layer.mlp, RoutedMLP)
        ]
        return _count_expert_rows(
            self, input_ids, routers, num_experts=4, indices_slot=1
        )
