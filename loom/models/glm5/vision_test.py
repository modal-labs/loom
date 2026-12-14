"""Exercise the shared frozen encoder using GLM's published checkpoint layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.engine import Microbatch
from loom.models.vision import VisionEncoder


def test_glm_padded_image_and_target_mask(tmp_path: Path) -> None:
    from transformers import Glm5NextConfig, Glm5NextVisionModel

    config = Glm5NextConfig(
        vision_config=dict(
            depth=1,
            hidden_size=32,
            num_heads=4,
            intermediate_size=64,
            projection_intermediate_size=64,
            out_hidden_size=32,
            patch_size=2,
            spatial_merge_size=2,
        ),
        image_token_id=123,
    )
    config.save_pretrained(tmp_path)
    processor = dict(
        patch_size=2,
        merge_size=2,
        temporal_patch_size=2,
        min_image_tokens=1,
        max_image_tokens=16,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"image_processor": processor})
    )
    tower = Glm5NextVisionModel(config.vision_config).eval()
    tower.load_state_dict(
        {k: v.bfloat16() for k, v in tower.state_dict().items()}, assign=True
    )
    weights = {f"model.visual.{key}": t for key, t in tower.state_dict().items()}
    save_file(weights, tmp_path / "vision.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "vision.safetensors")})
    )
    with pytest.raises(ValueError, match="does not support images"):
        VisionEncoder("glm-5.3", "cpu", tmp_path)
    encoder = VisionEncoder("glm-5.3-flash", "cpu", tmp_path)
    # A white 4x5 image becomes two adjacent 4x4 tiles, with black padding.
    pixels = torch.full((3, 4, 5), 255, dtype=torch.uint8)
    ids, image = encoder.encode(torch.tensor([1, 123, 2, 3]), pixels)
    assert ids.tolist() == [1, 123, 123, 2, 3]
    assert not image.features.requires_grad
    patches = torch.ones(8, 3, 2, 2, 2, dtype=torch.bfloat16)
    patches[4::2, :, :, :, 1] = -1
    patches[5::2] = -1
    with torch.no_grad():
        expected = tower(
            patches.flatten(1), grid_thw=torch.tensor([[1, 2, 4]])
        ).pooler_output
    torch.testing.assert_close(image.features, expected)
    batch = Microbatch(ids[None], images=(image,))
    assert batch.loss_mask is not None
    assert batch.loss_mask.tolist() == [[True, False, False, True, True]]
    with pytest.raises(ValueError, match="placeholder"):
        encoder.encode(ids, pixels)
