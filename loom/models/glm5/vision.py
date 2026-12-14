"""GLM-5.3-Flash still images use a padded canvas and ordinary text positions."""

from __future__ import annotations

import json
import math
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..vision import ImageTower, VisionCheckpoint, merged_patches


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    config = json.loads(checkpoint.path("processor_config.json").read_text())[
        "image_processor"
    ]
    project = partial(encode_image, checkpoint.visual(device), config, device=device)
    return ImageTower.from_features(checkpoint.config["image_token_id"], project)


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


@torch.no_grad()
def encode_image(
    tower: nn.Module, config: dict, rgb: Tensor, device: torch.device
) -> Tensor:
    patches, grid = merged_patches(_canvas(rgb[:3], config), config)
    return tower(
        patches.to(device=device, dtype=torch.bfloat16), grid_thw=grid.to(device)
    ).pooler_output
