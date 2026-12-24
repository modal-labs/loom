"""NVIDIA's Kimi K2.6 NVFP4 text configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import KimiK2


@dataclass(frozen=True, kw_only=True)
class KimiK2Config:
    hidden_size: int = 7168
    vocab_size: int = 163840
    pad_token_id: int = 163839
    num_hidden_layers: int = 61
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    mla_norm_eps: float = 1e-6
    num_attention_heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    index_topk: int = 0
    index_head_dim: int = 0
    index_n_heads: int = 0
    rope_parameters: ClassVar[dict[str, str | float]] = {
        "rope_type": "yarn",
        "rope_theta": 50000.0,
        "factor": 64.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    }
    intermediate_size: int = 18432
    first_k_dense_replace: int = 1
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 384
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.827


class KimiK2Preset(ModelPreset):
    has_experts = True
    custom_tokenizer = True

    def build(self, options: BuildOptions) -> KimiK2:
        from .loader import load_weights
        from .model import KimiK2

        config = KimiK2Config()
        return build_pretrained(
            self,
            options,
            lambda: KimiK2(config, options.expert_range(config.n_routed_experts)),
            load_weights,
            require_blackwell=True,
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from ..kimi_k3.vision import build_vision

        return build_vision(checkpoint, device)


PRESETS = {
    "kimi-k2.6-nvfp4": KimiK2Preset(
        "nvidia/Kimi-K2.6-NVFP4", "2fd3a800dedd098b8327eb49e93ebc75f85da19f"
    )
}
