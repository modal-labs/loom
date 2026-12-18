"""Frozen still-image encoder and projection for Muse Glimmer 1.5."""

from __future__ import annotations

import json
import math
from itertools import product

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from ..vision import ExpandPlaceholder, ImageTower, VisionCheckpoint
from .checkpoint import IMAGE_END_TOKEN_ID, IMAGE_START_TOKEN_ID


def _grid(height: int, width: int, stride: int, budget: int) -> tuple[int, int]:
    """Pick the closest aspect ratio among adjacent integral merged grids."""
    rows, cols = height / stride, width / stride
    if rows * cols > budget:
        ratio = cols / rows
        rows = math.sqrt(budget / ratio)
        cols = rows * ratio
    grids = set(
        product(
            (math.floor(rows), math.ceil(rows)), (math.floor(cols), math.ceil(cols))
        )
    )
    return min(
        ((h, w) for h, w in grids if 0 < h * w <= budget),
        key=lambda hw: abs(hw[0] / hw[1] - height / width),
        default=(min(budget, max(1, round(rows))), min(budget, max(1, round(cols)))),
    )


def image_patches(rgb: Tensor, processor: dict) -> tuple[Tensor, Tensor]:
    patch, merge = processor["patch_size"], processor["merge_size"]
    rows, cols = _grid(
        rgb.size(1), rgb.size(2), patch * merge, processor["max_image_tokens"]
    )
    h, w = rows * merge, cols * merge
    resized = F.interpolate(
        rgb[None, :3], (h * patch, w * patch), mode="lanczos", antialias=True
    )[0]
    mean = torch.tensor(processor["image_mean"])[:, None, None]
    std = torch.tensor(processor["image_std"])[:, None, None]
    scale = processor["rescale_factor"]
    pixels = (resized.float() - mean / scale) / (std / scale)
    # Patches stay in raster order until the tower's final pixel shuffle.
    # A still frame repeats the full RGB patch along the temporal axis.
    patches = pixels.view(3, h, patch, w, patch).permute(1, 3, 0, 2, 4)
    patches = patches.reshape(h * w, -1).repeat(1, processor["temporal_patch_size"])
    return patches, torch.tensor([[1, h, w]])


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    from accelerate import init_empty_weights
    from transformers import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm,
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionModel,
    )
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    processor = json.loads(checkpoint.path("processor_config.json").read_text())[
        "image_processor"
    ]
    config = MuseGlimmerConfig.from_dict(checkpoint.config)
    text, vision = config.text_config, config.vision_config
    assert isinstance(text, MuseGlimmerTextConfig)
    assert isinstance(vision, MuseGlimmerVisionConfig)
    with init_empty_weights(include_buffers=False):
        tower = nn.ModuleDict(
            {
                "vision_tower": MuseGlimmerVisionModel(vision),
                "vision_adapter": MuseGlimmerVisionAdapter(config),
                "vision_projection": nn.Linear(
                    config.projector_hidden_size, text.hidden_size, bias=False
                ),
                "perception_emb_norm": MuseGlimmerRMSNorm(
                    eps=text.rms_norm_eps, with_scale=False
                ),
            }
        )
    state = checkpoint.load(("model." + k for k in tower.state_dict()), device)
    tower.load_state_dict(
        {k.removeprefix("model."): v for k, v in state.items()}, assign=True
    )
    tower.to(device).eval().requires_grad_(False)

    def encode(rgb: Tensor, expand: ExpandPlaceholder) -> tuple[Tensor, ImageFeatures]:
        pixels, grid = image_patches(rgb, processor)
        grid = grid.to(device)
        # Glimmer 1.5 samples its learned position table in (row, column)
        # order. Some Transformers releases transpose the grid by default.
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, vision.pos_emb_height, padding="zeros"
        )
        features = tower["vision_tower"](
            pixels.to(device),
            grid_thw=grid,
            interp_indices=indices,
            interp_weights=weights,
        ).last_hidden_state
        features = tower["vision_adapter"](features)
        features = tower["perception_emb_norm"](tower["vision_projection"](features))

        # The chat template emits just <|patch|>. Match the processor's
        # expansion, keeping both delimiters in the language model's input.
        token = config.image_token_id
        ids = expand(len(features) + 2)
        span = (ids == token).nonzero().flatten()
        ids[span[0]] = IMAGE_START_TOKEN_ID
        ids[span[-1]] = IMAGE_END_TOKEN_ID
        return ids, ImageFeatures.from_tokens(ids, features, token)

    return ImageTower(config.image_token_id, encode)
