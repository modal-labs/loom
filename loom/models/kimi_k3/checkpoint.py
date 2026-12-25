"""Published Kimi K3 and K3.1 Pro text configurations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import torch

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import KimiK3


@dataclass(frozen=True, kw_only=True)
class KimiConfig:
    hidden_size: int = 7168
    vocab_size: int = 163840
    pad_token_id: int = 163839
    num_hidden_layers: int = 93
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    mla_norm_eps: float = 1e-5
    attn_res_block_size: int = 12
    num_attention_heads: int = 96
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    mla_use_nope: bool = True
    mla_use_output_gate: bool = True
    mla_layers: tuple[int, ...] = (*range(3, 92, 4), 92)
    linear_attn_config: ClassVar[dict[str, int | float | bool]] = {
        "num_heads": 96,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "use_full_rank_gate": True,
    }
    index_topk: int = 2048
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_norm_eps: float = 1e-5
    intermediate_size: int = 33792
    routed_expert_hidden_size: int = 3584
    moe_intermediate_size: int = 3072
    num_experts: int = 896
    num_experts_per_token: int = 16
    num_shared_experts: int = 2


@dataclass(frozen=True, kw_only=True)
class KimiPreset(ModelPreset):
    recurrent_chunk_size = 64
    has_experts = True
    custom_tokenizer = True
    config: KimiConfig

    def build(self, options: BuildOptions) -> KimiK3:
        from .loader import load_weights
        from .model import KimiK3

        layout = options.parallelism
        return build_pretrained(
            self,
            options,
            lambda: KimiK3(self.config, options.expert_range(self.config.num_experts)),
            partial(load_weights, stage_dense=layout is not None and layout.fsdp > 1),
            require_blackwell=True,
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import build_vision

        return build_vision(checkpoint, device)


PRESETS = {
    "kimi-k3": KimiPreset(
        "moonshotai/Kimi-K3",
        "f831ab66814297da540d832a5235f8e904f29d06",
        config=KimiConfig(index_topk=0, mla_norm_eps=1e-6),
    ),
    "kimi-k3.1-pro": KimiPreset(
        "moonshotai/Kimi-K3.1-Pro",
        "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
        config=KimiConfig(),
    ),
}
