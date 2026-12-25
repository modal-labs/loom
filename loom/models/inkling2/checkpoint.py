"""Pinned Inkling 2 text decoder layouts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from loom.numerics import DType

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

if TYPE_CHECKING:
    from .model import Inkling2

IMAGE_TOKEN_ID = 200054  # <|unused_200054|> in the checkpoint's chat template


@dataclass(frozen=True, kw_only=True)
class LoopConfig:
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int


@dataclass(frozen=True, kw_only=True)
class Inkling2Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    n_routed_experts: int
    loop_config: LoopConfig | None = None
    num_key_value_heads: int = 8
    head_dim: int = 128
    model_max_length: int = 1048576
    pad_token_id: int = 199999
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0
    num_experts_per_tok: int = 8
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    rms_norm_eps: float = 1e-6
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0

    def __post_init__(self) -> None:
        loop = self.loop_config
        if loop and (
            not 0 <= loop.core_start < loop.core_end <= self.num_hidden_layers
            or loop.core_start % self.n_layers_per_attn_res_block
            or loop.core_end % self.n_layers_per_attn_res_block
            or loop.num_passes < 1
        ):
            raise ValueError("Inkling loops require complete residual blocks")

    @property
    def local_layer_ids(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if (i + 1) % 6)

    def logical_layers(self, layer_idx: int) -> range:
        """Positions of one physical layer in the unrolled decoder."""
        loop = self.loop_config
        if loop and layer_idx >= loop.core_start:
            width = loop.core_end - loop.core_start
            if layer_idx < loop.core_end:
                return range(layer_idx, layer_idx + loop.num_passes * width, width)
            layer_idx += (loop.num_passes - 1) * width
        return range(layer_idx, layer_idx + 1)

    def expert_dtype(self, layer_idx: int) -> DType:
        # Both releases use MXFP8 for the final sixth of the physical layers.
        return (
            DType.MXFP8 if layer_idx >= self.num_hidden_layers * 5 // 6 else DType.NVFP4
        )


@dataclass(frozen=True)
class Inkling2Preset(ModelPreset):
    config: Inkling2Config

    has_experts = True

    def build(self, options: BuildOptions) -> Inkling2:
        from .loader import load_weights
        from .model import Inkling2

        if options.parallelism and options.parallelism.efsdp > 1:
            raise ValueError("Inkling 2 requires unsharded local expert banks")
        return build_pretrained(
            self,
            options,
            lambda: Inkling2(
                self.config,
                expert_range=options.expert_range(self.config.n_routed_experts),
            ),
            load_weights,
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import encode_image

        keys = (k for k in checkpoint.weight_map if k.startswith("model.visual."))
        weights = checkpoint.load(keys, device)
        project = partial(
            encode_image, checkpoint.config["vision_config"], weights, device=device
        )
        return ImageTower.from_features(IMAGE_TOKEN_ID, project)


_MINI = Inkling2Config(
    hidden_size=2304,
    num_hidden_layers=24,
    num_attention_heads=24,
    intermediate_size=1152,
    n_routed_experts=128,
    loop_config=LoopConfig(core_start=6, core_end=18, num_passes=3, gate_rank=64),
)

PRESETS = {
    "inkling-2-mini": Inkling2Preset(
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        _MINI,
    ),
    "inkling-2-mini-base": Inkling2Preset(
        "thinkingmachines/Inkling-2-Mini-Base",
        "b733a3f3232b24bf3f8015d80ca16705d972d40a",
        replace(_MINI, pad_token_id=199998),
    ),
    "inkling-2-small": Inkling2Preset(
        "thinkingmachines/Inkling-2-Small",
        "1df2d97d45210d94f781f42a6521392e5a539e46",
        Inkling2Config(
            hidden_size=4608,
            num_hidden_layers=48,
            num_attention_heads=48,
            intermediate_size=2304,
            n_routed_experts=384,
        ),
    ),
}
