"""Amazon Ergo 55B-active MXFP4 configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained

if TYPE_CHECKING:
    from .model import Ergo


@dataclass(frozen=True, kw_only=True)
class ErgoConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    attention_bias: bool = False
    global_attention_every_n_layers: int = 4
    local_attention_window: int = 512
    rope_theta: float = 1_000_000.0
    num_dense_blocks: int = 1
    first_dense_intermediate_size: int = 32768
    shared_intermediate_size: int = 8192
    moe_intermediate_size: int = 4096
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5

    @property
    def sliding_window(self) -> int:
        return self.local_attention_window

    @property
    def layer_types(self) -> tuple[str, ...]:
        return tuple(
            "sliding_attention"
            if (i + 1) % self.global_attention_every_n_layers
            else "full_attention"
            for i in range(self.num_hidden_layers)
        )


class ErgoPreset(ModelPreset):
    has_experts = True

    def build(self, options: BuildOptions) -> Ergo:
        from .loader import load_weights
        from .model import Ergo

        c = ErgoConfig()
        return build_pretrained(
            self,
            options,
            lambda: Ergo(c, options.expert_range(c.num_experts)),
            load_weights,
            require_blackwell=True,
        )


PRESETS = {
    "ergo": ErgoPreset("Amazon-FMR/Ergo", "6c3135eb42c8ef2ae46eb693e1a503f57432ff26")
}
