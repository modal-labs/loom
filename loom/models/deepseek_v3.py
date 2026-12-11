"""DeepSeek-V3 training preset and routed expert diagnostics."""

import torch
from torch import Tensor

from . import _count_expert_rows
from .transformers import TransformersLM, random_causal_lm, transformers_library


class DeepseekV3LM(TransformersLM):
    lora_targets = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")

    def __init__(self, causal_lm, lora_rank):
        super().__init__(causal_lm)
        # DeepseekV3TopkRouter casts both linear operands to FP32 regardless
        # of the checkpoint dtype; gradients accumulate in the leaf dtype.
        self.weight_operand_dtypes = {
            f"model.layers.{i}.mlp.gate.weight": torch.float32
            for i, layer in enumerate(self.model.layers)
            if hasattr(layer.mlp, "gate")
        }
        # Empty DeepSeek experts are skipped entirely during full training.
        self.ddp_find_unused_parameters = lora_rank == 0

    def expert_row_counts(self, input_ids: Tensor, *, packed=None) -> Tensor:
        config = self.backbone.config
        routers = [
            layer.mlp.gate
            for layer in self.backbone.layers
            if hasattr(layer.mlp, "gate")
        ]
        return _count_expert_rows(
            self, input_ids, routers, config.n_routed_experts, indices_slot=0
        )


def build_deepseek_v3(device, dtype, lora_rank):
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
