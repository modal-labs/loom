"""Qwen3.5 image encoding, separate from the trainable decoder and its adapters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from ..vision import ExpandPlaceholder, ImageTower, VisionCheckpoint, merged_patches
from .checkpoint import IMAGE_TOKEN_ID, HybridPreset

if TYPE_CHECKING:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeVisionModel,
    )

    type VisionTower = Qwen3_5VisionModel | Qwen3_5MoeVisionModel


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    encoder = QwenVision.from_checkpoint(checkpoint, device)
    processor = json.loads(checkpoint.path("preprocessor_config.json").read_text())

    def encode(rgb: Tensor, expand: ExpandPlaceholder) -> tuple[Tensor, ImageFeatures]:
        patches, grid = image_patches(rgb, processor)
        ids = expand(len(patches) // processor["merge_size"] ** 2)
        return ids, encoder.encode(ids, patches, grid)

    return ImageTower(encoder.image_token_id, encode)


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
        return cls.from_checkpoint(VisionCheckpoint(name, directory), device)

    @classmethod
    def from_checkpoint(
        cls, checkpoint: VisionCheckpoint, device: torch.device | str
    ) -> Self:
        if not isinstance(checkpoint.preset, HybridPreset):
            raise ValueError("Expected a multimodal Qwen preset")
        config = None
        if checkpoint.config["model_type"] == "qwen4_moe":
            # The released Qwen4 tower shares the Qwen3.5 MoE layout.
            from transformers import Qwen3_5MoeVisionConfig

            config = Qwen3_5MoeVisionConfig.from_dict(
                checkpoint.config["vision_config"]
            )
        tower = cast("VisionTower", checkpoint.visual(device, config))
        return cls(tower, checkpoint.config["image_token_id"])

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


def image_patches(rgb: Tensor, config: dict) -> tuple[Tensor, Tensor]:
    """Pack a still image in Qwen merger order."""
    _, h, w = rgb.shape
    if max(h, w) > 200 * min(h, w):
        raise ValueError("Qwen images must have an aspect ratio of at most 200:1")
    patch, merge = config["patch_size"], config["merge_size"]
    # Round to complete groups of patches within the checkpoint's pixel budget.
    stride = patch * merge
    minimum, maximum = config["size"]["shortest_edge"], config["size"]["longest_edge"]
    rows, cols = round(h / stride), round(w / stride)
    pixels = rows * cols * stride**2
    if pixels < minimum or pixels > maximum:
        budget, quantize = (
            (minimum, math.ceil) if pixels < minimum else (maximum, math.floor)
        )
        scale = math.sqrt(budget / (w * h)) / stride
        rows, cols = max(1, quantize(h * scale)), max(1, quantize(w * scale))

    resized = F.interpolate(
        rgb[None, :3],
        size=(rows * stride, cols * stride),
        mode="bicubic",
        antialias=True,
    )[0]
    return merged_patches(resized, config)
