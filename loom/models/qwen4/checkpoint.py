"""Qwen4 hybrid MoE release with compressed indexing and per-layer embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loom.parallelism import owned_expert_range

from ..qwen3_5.checkpoint import HybridPreset

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.parallelism import Parallelism

    from .model import Qwen4Moe


class Qwen4MoePreset(HybridPreset):
    max_context_length = 1048576
    supports_full_finetuning = True
    num_experts = 256
    tokenizer_subfolder = "tokenizer-compat"

    def build(self, parallelism: Parallelism | None) -> Qwen4Moe:
        from .model import Qwen4Moe

        config = self.config()
        return Qwen4Moe.from_config(
            config, owned_expert_range(config.num_experts, parallelism)
        )

    def config(self) -> Qwen4ExpTextConfig:
        # The release uses the Qwen4-Exp text schema, with different dimensions.
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (
            Qwen4ExpTextConfig,
        )

        return Qwen4ExpTextConfig(
            num_experts=self.num_experts,
            num_experts_per_tok=8,
            eos_token_id=248044,
            max_position_embeddings=self.max_context_length,
            hc_lowrank=256,
            ple_layer_ids=[2],
            ngram_vocab_size_base=10000000,
            make_ngram_vocab_size_divisible_by=512,
            split_ngram_parts=128,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            output_gate_type="sigmoid",
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
            use_cache=False,
        )


PRESETS = {
    "qwen4-35b-a3b": Qwen4MoePreset(
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    ),
}
