"""Snapshot selection for presets that build the decoder before loading weights."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .base import Model, ModelPreset


def prepare_snapshot(
    model: Model,
    preset: ModelPreset,
    device: torch.device,
    directory: Path | None,
    *,
    extra_files: tuple[str, ...] = (),
) -> Path | None:
    """Record the base checkpoint and locate its files unless building on meta."""
    if directory is not None:
        model.base_model_name_or_path = str(directory)
        return None if device.type == "meta" else directory

    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type == "meta":
        return None

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            preset.checkpoint,
            revision=preset.revision,
            allow_patterns=[
                "model*.safetensors",
                "model.safetensors.index.json",
                *extra_files,
            ],
        )
    )
