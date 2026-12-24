"""Frozen GLM image towers with padded canvases and optional multimodal RoPE."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from ..vision import (
    ExpandPlaceholder,
    ImageTower,
    VisionCheckpoint,
    image_positions,
    merged_patches,
)

if TYPE_CHECKING:
    from .checkpoint import Glm5Config


def _canvas(rgb: Tensor, config: dict) -> Tensor:
    """Fit an aligned canvas to the merge token budget without stretching the image."""
    _, h, w = rgb.shape
    side = config["patch_size"] * config["merge_size"]
    low, high = config["min_image_tokens"], config["max_image_tokens"]

    def tiles(height: int) -> tuple[int, int]:
        width = max(1, w * height // h)
        return math.ceil(height / side), math.ceil(width / side)

    rows, cols = tiles(h)
    if rows * cols < low:
        scale = math.sqrt(low / (w * h))
        rows, cols = math.ceil(h * scale), math.ceil(w * scale)
    if rows * cols > high:
        lo, hi = 1, h
        rows = cols = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            y, x = tiles(mid)
            if y * x <= high:
                rows, cols = y, x
                lo = mid + 1
            else:
                hi = mid - 1
    height, width = rows * side, cols * side
    scale = min(height / h, width / w)
    if h * w >= low * side**2:
        scale = min(1.0, scale)
    y, x = max(1, int(h * scale)), max(1, int(w * scale))
    pixels = F.interpolate(rgb[None], size=(y, x), mode="bicubic", antialias=True)[0]
    return F.pad(pixels, (0, width - x, 0, height - y))


def load_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    config = json.loads(checkpoint.path("processor_config.json").read_text())[
        "image_processor"
    ]
    token = checkpoint.config["image_token_id"]
    loop = checkpoint.config["model_type"] == "glm_loop"
    vision = None
    if loop:
        # GLM-5.4 shares Flash's tower layout, without its SwiGLU clamp.
        from transformers import Glm5NextVisionConfig

        vision = Glm5NextVisionConfig.from_dict(
            checkpoint.config["vision_config"], swiglu_limit=math.inf
        )
    tower = checkpoint.visual(device, vision)

    @torch.no_grad()
    def encode(rgb: Tensor, expand: ExpandPlaceholder) -> tuple[Tensor, ImageFeatures]:
        patches, grid = merged_patches(_canvas(rgb[:3], config), config)
        features = tower(
            patches.to(device=device, dtype=torch.bfloat16), grid_thw=grid.to(device)
        ).pooler_output
        ids = expand(len(features))
        if not loop:
            return ids, ImageFeatures.from_tokens(ids, features, token)
        indices, positions = image_positions(
            ids.cpu() == token, grid, config["merge_size"]
        )
        return ids, ImageFeatures(features, indices.to(device), positions.to(device))

    return ImageTower(token, encode)


def image_rotary(config: Glm5Config, positions: Tensor) -> Tensor:
    """Interleave temporal, height and width coordinates for GLM-5.4's MLA."""
    rope = config.rope_parameters
    # Each frequency starts on its cyclic axis, skipping exhausted sections.
    remaining = list(rope["mrope_section"])
    axes = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while not remaining[axis]:
            axis = (axis + 1) % 3
        remaining[axis] -= 1
        axes.append(axis)
    device = positions.device
    pairs = torch.arange(len(axes), device=device, dtype=torch.float32)
    freq = 1.0 / rope["rope_theta"] ** (2 * pairs / config.qk_rope_head_dim)
    select = torch.tensor(axes, device="cpu").to(device, non_blocking=True)
    phase = positions.reshape(3, -1).T.float().index_select(1, select) * freq
    return torch.stack((phase.cos(), phase.sin()), -1).flatten(1)
