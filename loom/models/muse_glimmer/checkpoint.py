"""Pinned BF16 Muse Glimmer 1.5 checkpoint and its offline text configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..base import BuildOptions, ModelPreset

if TYPE_CHECKING:
    import torch
    from transformers import MuseGlimmerTextConfig

    from ..vision import ImageTower, VisionCheckpoint
    from .model import MuseGlimmer


# The processor wraps each run of patches with these tokenizer delimiters.
IMAGE_START_TOKEN_ID = 200080
IMAGE_END_TOKEN_ID = 200081
VIDEO_TOKEN_ID = 200091
IMAGE_TOKEN_ID = 200092


class MuseGlimmerPreset(ModelPreset):
    def build(self, options: BuildOptions) -> MuseGlimmer:
        from loom.hardware import require_training_gpu

        from ..snapshot import prepare_snapshot
        from .loader import load_weights
        from .model import MuseGlimmer

        if options.device.type != "meta":
            require_training_gpu(options.device)
        pretrained = options.weights == "pretrained"
        model = MuseGlimmer(
            self.config(),
            device="meta" if pretrained else options.device,
            dtype=options.dtype,
        )
        if pretrained and (
            path := prepare_snapshot(model, self, options.device, options.directory)
        ):
            load_weights(model, path, options.device)
        return model

    @property
    def supports_full_finetuning(self) -> bool:
        return True

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import build_vision

        return build_vision(checkpoint, device)

    def config(self) -> MuseGlimmerTextConfig:
        from transformers import MuseGlimmerTextConfig

        # Transformers derives the three sliding layers and one global NoPE
        # layer per group from the layer count and the shared RoPE base.
        return MuseGlimmerTextConfig(
            hidden_size=6656,
            intermediate_size=19968,
            num_hidden_layers=52,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            sliding_window=2048,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            max_position_embeddings=1048576,
            vocab_size=202048,
            pad_token_id=200018,
            use_cache=False,
        )


PRESETS = {
    "muse-glimmer-1.5": MuseGlimmerPreset(
        "meta-models/Muse-Glimmer-1.5-30B",
        "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    )
}
