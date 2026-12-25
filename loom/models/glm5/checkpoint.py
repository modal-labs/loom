"""Offline text layouts for the published GLM-5 checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import torch

from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import Glm5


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
    expert_dtype: DType = DType.BF16
    linear_dtype: DType | None = None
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
    index_hadamard: bool = False
    activation: MoEActivation = MoEActivation.SWIGLU
    hc_mult: int = 1
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    linear_attn_config: dict = field(default_factory=dict)
    loop_prelude_layers: int = 0
    loop_layers: int = 0
    loop_cycles: int = 1
    loop_coda_layers: int = 0
    loop_swa_window: int = 0

    @cached_property
    def indexer_types(self) -> tuple[str, ...]:
        # In GLM-5.3 and GLM-5.4 the first two layers select independently, then one
        # selection is shared across each four-layer group starting at layer 2.
        return tuple(
            "full" if self.linear_attn_config or i < 2 or i % 4 == 2 else "shared"
            for i in range(self.num_hidden_layers)
        )


@dataclass(frozen=True, kw_only=True)
class Glm5Preset(ModelPreset):
    has_experts = True
    variant: Literal["glm-5.3", "glm-5.3-flash", "glm-5.4"]

    def build(self, options: BuildOptions) -> Glm5:
        from .loader import load_weights
        from .model import Glm5

        config = self.config(full_finetuning=options.full_finetuning)
        return build_pretrained(
            self,
            options,
            lambda: Glm5(config, options.expert_range(config.n_routed_experts)),
            load_weights,
            require_blackwell=True,
        )

    @property
    def recurrent_chunk_size(self) -> int:
        return 64 if self.variant == "glm-5.3-flash" else 1

    @property
    def supports_full_finetuning(self) -> bool:
        return self.variant == "glm-5.3-flash"

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower | None:
        if self.variant == "glm-5.3":
            return None
        from .vision import load_vision

        return load_vision(checkpoint, device)

    def config(self, *, full_finetuning: bool = False) -> Glm5Config:
        if self.variant == "glm-5.3":
            return Glm5Config(expert_dtype=DType.FP8_BLOCK)
        if self.variant == "glm-5.4":
            return Glm5Config(
                expert_dtype=DType.MXFP8,
                linear_dtype=DType.MXFP8,
                mla_norm_eps=1e-5,
                index_hadamard=True,
                rope_parameters={"rope_theta": 8_000_000, "mrope_section": (8, 12, 12)},
                loop_prelude_layers=26,
                loop_layers=28,
                loop_cycles=2,
                loop_coda_layers=24,
                loop_swa_window=128,
            )
        assert self.variant == "glm-5.3-flash"
        return Glm5Config(
            hidden_size=4096,
            expert_dtype=DType.BF16 if full_finetuning else DType.FP8_BLOCK,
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
        "zai-org/GLM-5.3",
        "ba32f8c19c8738e2c57c71798c601d477a7bf844",
        variant="glm-5.3",
    ),
    "glm-5.3-flash": Glm5Preset(
        "zai-org/GLM-5.3-Flash",
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        variant="glm-5.3-flash",
    ),
    "glm-5.4": Glm5Preset(
        "zai-org/GLM-5.4",
        "e123c583d8cea643b7fec941d9b4b925a4ca4c2b",
        variant="glm-5.4",
    ),
}
