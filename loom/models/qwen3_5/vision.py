"""Qwen3.5 image encoding, separate from the trainable decoder and its adapters."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from .checkpoint import IMAGE_TOKEN_ID, PRESETS

if TYPE_CHECKING:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeVisionModel,
    )

    type VisionTower = Qwen3_5VisionModel | Qwen3_5MoeVisionModel


class QwenVision:
    """Frozen vision tower and patch merger. The caller owns image preprocessing."""

    def __init__(
        self, tower: VisionTower, image_token_id: int = IMAGE_TOKEN_ID
    ) -> None:
        self.tower = tower.eval().requires_grad_(False)
        self.image_token_id = image_token_id

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        device: torch.device | str,
        directory: str | Path | None = None,
    ) -> Self:
        """Read only model.visual.* from the same pinned checkpoint as the decoder."""
        from accelerate import init_empty_weights
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModel

        preset = PRESETS.get(name)
        if preset is None:
            raise ValueError(f"Unknown Qwen3.5-family preset {name!r}")

        def asset(filename: str) -> Path:
            if not filename or Path(filename).name != filename:
                raise ValueError(f"Invalid Qwen checkpoint file {filename!r}")
            if directory is not None:
                return Path(directory) / filename
            return Path(
                hf_hub_download(preset.checkpoint, filename, revision=preset.revision)
            )

        config = AutoConfig.from_pretrained(
            str(asset("config.json")), local_files_only=True
        )
        # Preserve the vision tower's non-persistent FP32 rotary buffers.
        with init_empty_weights(include_buffers=False):
            tower = cast("VisionTower", AutoModel.from_config(config.vision_config))
        index = json.loads(asset("model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        shards: dict[str, list[str]] = defaultdict(list)
        for key in tower.state_dict():
            filename = index.get("model.visual." + key)
            if not filename:
                raise ValueError(f"Missing Qwen vision tensor model.visual.{key}")
            shards[filename].append(key)
        state = {}
        for shard, keys in shards.items():
            with safe_open(asset(shard), framework="pt", device="cpu") as reader:
                for key in keys:
                    state[key] = reader.get_tensor("model.visual." + key).to(
                        device=device, dtype=torch.bfloat16
                    )
        tower.load_state_dict(state, assign=True)
        return cls(tower.to(device), config.image_token_id)

    @torch.no_grad()
    def encode(
        self,
        input_ids: Tensor,
        pixel_values: Tensor,
        image_grid_thw: Tensor,
    ) -> ImageFeatures:
        """Encode one document with expanded image tokens and HF processor patches."""
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.long, torch.int):
            raise ValueError("Expected one document of expanded integer token IDs")
        if (
            image_grid_thw.ndim != 2
            or image_grid_thw.size(1) != 3
            or image_grid_thw.dtype not in (torch.long, torch.int)
            or not len(image_grid_thw)
        ):
            raise ValueError("Expected integer image_grid_thw [images, 3]")

        # Validate the full document before running the tower or splitting for CP.
        grid = image_grid_thw.to(device="cpu", dtype=torch.long)
        indices, positions = _image_positions(
            input_ids.cpu() == self.image_token_id, grid, self.tower.spatial_merge_size
        )
        config = self.tower.config
        patch_width = (
            config.in_channels * config.temporal_patch_size * config.patch_size**2
        )
        patches = int(grid.prod(-1).sum())
        if (
            pixel_values.shape != (patches, patch_width)
            or not pixel_values.is_floating_point()
            or not torch.isfinite(pixel_values).all()
        ):
            raise ValueError(
                f"Expected finite image patches [{patches}, {patch_width}]"
            )

        device = self.tower.device
        pixels = pixel_values.to(device=device, dtype=self.tower.dtype)
        features = self.tower(pixels, grid_thw=grid.to(device)).pooler_output
        return ImageFeatures(
            features=features,
            indices=indices.to(device),
            position_ids=positions.to(device),
        )


def _image_positions(mask: Tensor, grid: Tensor, merge: int) -> tuple[Tensor, Tensor]:
    """Construct interleaved M-RoPE coordinates in original document order."""
    spans = F.pad(mask, (1, 1)).diff().nonzero().view(-1, 2).tolist()
    if len(spans) != len(grid):
        raise ValueError("Expected one image token span per image grid")
    positions = torch.arange(mask.numel(), device=mask.device).repeat(3, 1)
    cursor = delta = 0
    for (start, end), (t, h, w) in zip(spans, grid.tolist(), strict=True):
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError(
                "Expected a still image grid divisible by the spatial merge size"
            )
        rows, cols = h // merge, w // merge
        if end - start != rows * cols:
            raise ValueError("Image token count does not match the merged grid")
        positions[:, cursor:start] -= delta
        patch = torch.arange(end - start, device=mask.device)
        positions[:, start:end] = (
            start
            - delta
            + torch.stack((torch.zeros_like(patch), patch // cols, patch % cols))
        )
        # Text resumes one position beyond the largest coordinate of this image.
        delta += end - start - max(rows, cols)
        cursor = end
    positions[:, cursor:] -= delta
    return mask.nonzero().flatten(), positions
