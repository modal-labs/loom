from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import MuseGlimmerForConditionalGeneration

from loom._testing import (
    small_muse_glimmer_config,
    small_muse_glimmer_multimodal_config,
)
from loom.models.vision import VisionEncoder
from loom.multimodal import ImageBatch

from .model import MuseGlimmer
from .vision import image_patches


def test_still_image_projection_and_decoder(tmp_path: Path) -> None:
    torch.manual_seed(43)
    text = small_muse_glimmer_config()
    config = small_muse_glimmer_multimodal_config(text)
    config.image_token_id = 120
    hf = MuseGlimmerForConditionalGeneration(config).eval().requires_grad_(False)
    config.save_pretrained(tmp_path)
    processor = dict(
        patch_size=2,
        merge_size=2,
        temporal_patch_size=2,
        max_image_tokens=2,
        rescale_factor=1 / 255,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"image_processor": processor})
    )
    weights = {
        k: v.bfloat16()
        for k, v in hf.state_dict().items()
        if k.startswith("model.vision_")
    }
    hf.load_state_dict(weights, strict=False, assign=True)
    save_file(weights, tmp_path / "vision.safetensors")
    index = dict.fromkeys(weights, "vision.safetensors")
    index["lm_head.weight"] = "not-downloaded.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )

    rgb = torch.randint(256, (3, 8, 16), dtype=torch.uint8)
    encoder = VisionEncoder("muse-glimmer-1.5", "cpu", directory=tmp_path)
    ids, image = encoder.encode(torch.tensor([1, 120, 2]), rgb)
    assert ids.tolist() == [1, 200080, 120, 120, 200081, 2]
    # Map the real tokenizer delimiters into the tiny decoder vocabulary.
    ids[1], ids[-2] = 118, 119
    assert not image.features.requires_grad
    pixels = F.interpolate(rgb[None], (4, 8), mode="lanczos", antialias=True)
    patches = F.unfold((pixels.float() - 127.5) / 127.5, 2, stride=2)[0].T.repeat(1, 2)
    grid = torch.tensor([[1, 2, 4]])
    torch.testing.assert_close(image_patches(rgb, processor), (patches, grid))
    # A 2×4 grid samples the 4×4 learned table midway between adjacent rows.
    starts = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11])
    expected = hf.model.get_image_features(
        patches,
        grid,
        interp_indices=torch.stack((starts, starts + 4), dim=1),
        interp_weights=torch.full((8, 2), 0.5),
    )
    torch.testing.assert_close(image.features, expected.pooler_output[0])
    native = MuseGlimmer(text, device="cpu", dtype=torch.float32)
    state = hf.state_dict()
    native.load_state_dict({k: state[k] for k in native.state_dict()})
    batch = ImageBatch.pack((image,), ids[None], None)
    torch.testing.assert_close(
        native(ids[None], images=batch),
        hf(ids[None], mm_encoder_outputs={"image": expected}).logits,
    )
