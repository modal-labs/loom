"""DeepSeek-V3 training preset and routed expert diagnostics."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.layers.adapter_routing import current_adapter_routing, routed_rows

from ..base import _count_expert_rows
from ..transformers import TransformersLM, random_causal_lm, transformers_library

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


def _routed_moe(
    self: nn.Module, hidden_states: Tensor, topk_indices: Tensor, topk_weights: Tensor
) -> Tensor:
    """Gather each record's adapter ID with its expert input before applying LoRA."""
    routing = current_adapter_routing()
    if routing is None or len(routing.spans) == 1:
        return type(self).moe(self, hidden_states, topk_indices, topk_weights)
    out = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    for expert_index, expert in enumerate(self.experts):
        rows, positions = torch.where(topk_indices == expert_index)
        if rows.numel():
            with routed_rows(rows):
                updates = expert(hidden_states.index_select(0, rows))
            out.index_add_(0, rows, updates * topk_weights[rows, positions, None])
    return out.to(hidden_states.dtype)


class DeepseekV3LM(TransformersLM):
    lora_targets = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
    lora_attention_targets = (*lora_targets, "o_proj")
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, causal_lm: nn.Module, lora_rank: int) -> None:
        super().__init__(causal_lm)
        # DeepseekV3TopkRouter casts both linear operands to FP32 regardless
        # of the checkpoint dtype; gradients accumulate in the leaf dtype.
        self.weight_operand_dtypes = {
            f"model.layers.{i}.mlp.gate.weight": torch.float32
            for i, layer in enumerate(self.model.layers)
            if hasattr(layer.mlp, "gate")
        }
        # Empty DeepSeek experts (including their adapters) are skipped entirely.
        self.ddp_find_unused_parameters = True
        if lora_rank > 0:
            for layer in self.model.layers:
                if hasattr(layer.mlp, "experts"):
                    layer.mlp.moe = MethodType(_routed_moe, layer.mlp)

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        config = self.backbone.config
        routers = [
            layer.mlp.gate
            for layer in self.backbone.layers
            if hasattr(layer.mlp, "gate")
        ]
        return _count_expert_rows(
            self,
            input_ids,
            routers,
            config.n_routed_experts,
            indices_slot=0,
            packed=packed,
            context_parallel=context_parallel,
        )


def build_deepseek_v3(
    device: torch.device | str, dtype: torch.dtype, lora_rank: int
) -> DeepseekV3LM:
    config = transformers_library().DeepseekV3Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=16,
        n_shared_experts=1,
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        use_cache=False,
    )
    return DeepseekV3LM(random_causal_lm(config, device, dtype), lora_rank)
