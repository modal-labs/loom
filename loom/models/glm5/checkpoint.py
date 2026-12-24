"""Offline text layouts for the published GLM-5 checkpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property, partial

import torch

from loom.layers.moe_config import MoEActivation

from ..base import ModelPreset
from ..vision import ImageTower, VisionCheckpoint


@dataclass(frozen=True)
class Loop:
    start: int = 26
    stop: int = 54
    window: int = 128


@dataclass(frozen=True, kw_only=True)
class Glm5Config:
    hidden_size: int = 6144
    num_hidden_layers: int = 78
    vocab_size: int = 154880
    pad_token_id: int = 154820
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    mla_norm_eps: float = 1e-6
    intermediate_size: int = 12288
    first_k_dense_replace: int = 3
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2048
    routed_scaling_factor: float = 2.5
    num_attention_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rope_parameters: dict = field(default_factory=lambda: {"rope_theta": 8_000_000})
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_kpool: int = 1
    # Rank keys on the E4M3 values that SGLang keeps in its index cache.
    index_fp8: bool = False
    activation: MoEActivation = MoEActivation.SWIGLU
    hc_mult: int = 1
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    linear_attn_config: dict = field(default_factory=dict)

    loop: Loop | None = None

    @property
    def layer_groups(self) -> tuple[tuple[range, int | None], ...]:
        """Physical layer IDs in execution order and the gate applied after each group."""
        if self.loop is None:
            return ((range(self.num_hidden_layers), None),)
        first, stop = self.loop.start, self.loop.stop
        return (
            (range(first), None),
            (range(first, stop), 0),
            (range(first, stop), 1),
            (range(stop, self.num_hidden_layers), None),
        )

    @cached_property
    def indexer_types(self) -> tuple[str, ...]:
        # In GLM-5.3 the first two layers select independently, then one
        # selection is shared across each four-layer group starting at layer 2.
        return tuple(
            "full" if self.linear_attn_config or i < 2 or i % 4 == 2 else "shared"
            for i in range(self.num_hidden_layers)
        )


@dataclass(frozen=True, kw_only=True)
class Glm5Preset(ModelPreset):
    has_experts = True
    flash: bool = False
    loop: bool = False

    @property
    def recurrent_chunk_size(self) -> int:
        return 64 if self.flash else 1

    @property
    def supports_full_finetuning(self) -> bool:
        return self.flash

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower | None:
        if not self.flash:
            return None
        from .vision import encode_image

        config = json.loads(checkpoint.path("processor_config.json").read_text())[
            "image_processor"
        ]
        project = partial(
            encode_image, checkpoint.visual(device), config, device=device
        )
        return ImageTower.from_features(checkpoint.config["image_token_id"], project)

    def config(self) -> Glm5Config:
        if self.loop:
            return Glm5Config(mla_norm_eps=1e-5, index_fp8=True, loop=Loop())
        if not self.flash:
            return Glm5Config()
        return Glm5Config(
            hidden_size=4096,
            mla_norm_eps=1e-5,
            num_hidden_layers=45,
            n_routed_experts=288,
            q_lora_rank=1536,
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            rope_parameters={},
            index_kpool=4,
            activation=MoEActivation.CLAMPED_SWIGLU,
            hc_mult=4,
            linear_attn_config={
                "num_heads": 64,
                "head_dim": 128,
                "gate_lower_bound": -5.0,
                "short_conv_kernel_size": 4,
                "kda_layers": tuple(i for i in range(45) if i % 4 != 3),
            },
        )


PRESETS = {
    "glm-5.3": Glm5Preset(
        "zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844"
    ),
    "glm-5.4": Glm5Preset(
        "zai-org/GLM-5.4", "e123c583d8cea643b7fec941d9b4b925a4ca4c2b", loop=True
    ),
    "glm-5.3-flash": Glm5Preset(
        "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", flash=True
    ),
}
