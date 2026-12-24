"""Pinned Mistral-format NemoChonk snapshots and hybrid layer layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import Mistral5


@dataclass(frozen=True, kw_only=True)
class Mistral5Config:
    hidden_size: int = 3072
    intermediate_size: int = 12288
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    gdp_heads: int = 24
    gdp_key_dim: int = 128
    gdp_value_dim: int = 64
    gdp_conv_size: int = 4
    gdp_householders: int = 3
    decay_lower_bound: float | None = None
    n_heads: int = 16
    head_dim: int = 256
    index_n_heads: int = 4
    index_head_dim: int = 128
    index_topk: int = 2048
    index_norm_eps: float = 1e-6
    num_experts: int = 512
    num_experts_per_token: int = 10
    expert_latent_dim: int = 768
    expert_hidden_dim: int = 4096
    router_bias_space: Literal["score", "logit"] = "score"
    routed_scale: float = 3.16

    @property
    def blocks(self) -> tuple[tuple[int, str], ...]:
        """Pair each mixer with its optional FFN, retaining checkpoint offsets."""
        pattern = self.hybrid_layer_pattern
        blocks = []
        i = 0
        while i < len(pattern):
            if pattern[i] not in "M*":
                raise ValueError(f"Expected a Mistral 5 mixer at sublayer {i}")
            end = i + 1
            if end < len(pattern) and pattern[end] in "-E":
                end += 1
            blocks.append((i, pattern[i:end]))
            i = end
        return tuple(blocks)


@dataclass(frozen=True, kw_only=True)
class Mistral5Preset(ModelPreset):
    has_experts = True
    weight_index = "consolidated.safetensors.index.json"
    recurrent_chunk_size = 64
    config: Mistral5Config

    def build(self, options: BuildOptions) -> Mistral5:
        from .loader import load_weights
        from .model import Mistral5

        return build_pretrained(
            self,
            options,
            lambda: Mistral5(
                self.config, options.expert_range(self.config.num_experts)
            ),
            load_weights,
            require_blackwell=True,
            extra_files=("consolidated*.safetensors", self.weight_index),
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import build_vision

        return build_vision(checkpoint, device)


PRESETS = {
    "mistral-5-nano-preview": Mistral5Preset(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
        config=Mistral5Config(),
    ),
    "mistral-5-flash-preview": Mistral5Preset(
        "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "5941d164b2d55751022d52304750b9878eafac29",
        config=Mistral5Config(
            hidden_size=5632,
            intermediate_size=22528,
            hybrid_layer_pattern=(
                "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM"
                "*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
            ),
            gdp_heads=40,
            decay_lower_bound=-20.0,
            n_heads=32,
            index_n_heads=8,
            expert_latent_dim=1536,
            expert_hidden_dim=7168,
            router_bias_space="logit",
        ),
    ),
}
