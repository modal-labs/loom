"""Exercise the shared frozen encoder using GLM's published checkpoint layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.engine import Microbatch
from loom.layers.mla import MLA
from loom.models.vision import VisionEncoder

from .checkpoint import PRESETS
from .vision import image_rotary


@pytest.mark.parametrize("name", ["glm-5.3-flash", "glm-5.4"])
def test_glm_padded_image_and_target_mask(tmp_path: Path, name: str) -> None:
    from transformers import Glm5NextVisionConfig, Glm5NextVisionModel

    loop = name == "glm-5.4"
    vision = dict(
        depth=1,
        hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        projection_intermediate_size=96,
        out_hidden_size=32,
        patch_size=2,
        spatial_merge_size=2,
    )
    model_type = "glm_loop" if loop else "glm5_next"
    tower_config = Glm5NextVisionConfig.from_dict(vision)
    if loop:
        tower_config.swiglu_limit = float("inf")
    tower = Glm5NextVisionModel(tower_config)
    config = dict(model_type=model_type, vision_config=vision, image_token_id=123)
    (tmp_path / "config.json").write_text(json.dumps(config))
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
    tower.eval()
    if loop:
        # Verify GLM-5.4 does not apply Flash's activation clamp.
        with torch.no_grad():
            tower.get_parameter("blocks.0.mlp.gate_proj.bias")[0] = 40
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
    encoder = VisionEncoder(name, "cpu", tmp_path)
    # A white 4x5 image becomes two adjacent 4x4 tiles, with black padding.
    pixels = torch.full((3, 4, 5), 255, dtype=torch.uint8)
    ids, image = encoder.encode(torch.tensor([1, 123, 2, 3]), pixels)
    assert ids.tolist() == [1, 123, 123, 2, 3]
    assert not image.features.requires_grad
    if loop:
        assert image.position_ids.tolist() == [
            [0, 1, 1, 3, 4],
            [0, 1, 1, 3, 4],
            [0, 1, 2, 3, 4],
        ]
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


def test_glm_loop_rotary_sections_and_text_equivalence() -> None:
    config = PRESETS["glm-5.4"].config()
    with torch.device("meta"):
        layer = MLA(config, 0)
    text = torch.arange(8).view(2, 4)
    positions = torch.stack((text, text + 10, text + 20))
    tables = layer._rotary(positions).view(3, 8, 32, 2)
    axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    expected = torch.stack([tables[a, :, i] for i, a in enumerate(axes)], dim=1)
    assert torch.equal(image_rotary(config, positions), expected.flatten(1))
    assert torch.equal(
        image_rotary(config, text.expand(3, -1, -1)), layer._rotary(text)
    )
