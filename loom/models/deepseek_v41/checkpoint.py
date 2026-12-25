"""The published DeepSeek V4.1 Flash text decoder."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import DeepseekV41


class DeepseekV41Preset(ModelPreset):
    has_experts = True

    def build(self, options: BuildOptions) -> DeepseekV41:
        from .loader import load_weights
        from .model import DeepseekV41

        config = DeepseekV41Config()
        return build_pretrained(
            self,
            options,
            lambda: DeepseekV41(config, options.expert_range(config.n_routed_experts)),
            load_weights,
            require_blackwell=True,
            extra_files=("tokenizer.json",),
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import encode_image

        keys = (
            k
            for k in checkpoint.weight_map
            if k.startswith(("vision.", "aligner.", "image_"))
        )
        weights = checkpoint.load(keys, device)
        project = partial(
            encode_image, checkpoint.config["vision_config"], weights, device=device
        )
        return ImageTower.from_features(checkpoint.config["image_token_id"], project)


PRESETS = {
    "deepseek-v4.1-flash": DeepseekV41Preset(
        "deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6"
    ),
    "deepseek-v4.1-flash-1017": DeepseekV41Preset(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "08c8657f02291e11b6f6b63e0e16014f8e748518",
    ),
    "deepseek-v4.1-flash-1214": DeepseekV41Preset(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
    ),
}


@dataclass(frozen=True, kw_only=True)
class DeepseekV41Config:
    vocab_size: int = 129280
    image_token_id: int = 129264
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-20
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    rope_theta: float = 10000
    compress_rope_theta: float = 160000
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    moe_intermediate_size: int = 2304
    n_routed_experts: int = 384
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
