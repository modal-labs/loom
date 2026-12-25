"""Compare mixed packed documents to separate Hugging Face image forwards on CPU."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional as F

from loom.engine import Microbatch, PackedDocuments, prepare_microbatch
from loom.kernels.attention._testing import reference_attention
from loom.layers.linear import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.models.vision import VisionCheckpoint, VisionEncoder

from .model import Qwen3_5
from .vision import QwenVision


def _norm(
    x: Tensor,
    gain: Tensor,
    eps: float,
    *,
    rotary: tuple[Tensor, Tensor] | None,
    zero_centered: bool,
) -> Tensor:
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    assert zero_centered
    out = F.rms_norm(x, gain.shape, 1 + gain, eps)
    if rotary is None:
        return out
    return apply_rotary_pos_emb(out, out, *rotary, unsqueeze_dim=2)[0]


def test_frozen_vision_packed_lora(tmp_path: Path) -> None:
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
    )

    torch.manual_seed(14)
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=96,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
            layer_types=["full_attention", "full_attention"],
            use_cache=False,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000000,
                partial_rotary_factor=0.25,
                mrope_interleaved=True,
                mrope_section=[11, 11, 10],
            ),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=96,
            num_position_embeddings=64,
        ),
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    hf = Qwen3_5ForConditionalGeneration(config).eval().requires_grad_(False)
    config.save_pretrained(tmp_path)
    visual = {k: v for k, v in hf.state_dict().items() if k.startswith("model.visual.")}
    save_file(visual, tmp_path / "vision.safetensors")
    index = dict.fromkeys(visual, "vision.safetensors")
    index["lm_head.weight"] = "not-downloaded.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    encoder = QwenVision(VisionCheckpoint("qwen3.5-9b", tmp_path), "cpu")
    assert not encoder.tower.training
    assert all(not p.requires_grad for p in encoder.tower.parameters())
    # Keep the oracle's nonpersistent rotary frequencies in FP32 too.
    hf.model.visual.load_state_dict(
        {k: v.bfloat16() for k, v in hf.model.visual.state_dict().items()}, assign=True
    )
    torch.testing.assert_close(encoder.tower.state_dict(), hf.model.visual.state_dict())
    # The public pixel API expands a single placeholder and retains Qwen's
    # three-axis rotary positions, even when no chat template is involved.
    processor = dict(
        patch_size=4,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size={"shortest_edge": 384, "longest_edge": 384},
    )
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    ids, image = VisionEncoder("qwen3.5-9b", "cpu", tmp_path).encode(
        torch.tensor([122, 120, 123]), torch.full((3, 16, 24), 255, dtype=torch.uint8)
    )
    assert ids.tolist() == [122, *([120] * 6), 123]
    reference = encoder.encode(ids, torch.ones(24, 96), torch.tensor([[1, 4, 6]]))
    torch.testing.assert_close(image.features, reference.features)
    torch.testing.assert_close(image.position_ids, reference.position_ids)

    assert isinstance(config.text_config, Qwen3_5TextConfig)
    model = Qwen3_5(config.text_config)
    model.image_token_id = config.image_token_id
    model.load_state_dict({k: v for k, v in hf.state_dict().items() if k not in visual})
    model.attach_adapters((LoRAConfig(rank=4),))

    # Treat the equivalent merged weight as a trainable leaf in the oracle.
    factors = []
    for path in model.lora_targets:
        layer = model.get_submodule(path)
        assert isinstance(layer, LoRALinear)
        a, b = layer.active_weights()
        weight = hf.get_parameter(path + ".weight")
        with torch.no_grad():
            b.normal_(std=0.035)
            weight.addmm_(b, a)
        factors.append((a, b, weight.requires_grad_()))

    # Two different image grids within a document, followed by a text-only row.
    doc = torch.tensor([1, 122, *([120] * 6), 123, 2, 122, 120, 120, 123, 4, 5])
    text = torch.tensor([6, 7, 8, 9])
    grid = torch.tensor([[1, 4, 6], [1, 4, 2]])
    pixels = torch.randn(32, 96)
    images = encoder.encode(doc, pixels, grid)
    assert not images.features.requires_grad
    with pytest.raises(ValueError, match="token count"):
        encoder.encode(doc, pixels, grid.flip(0))
    with pytest.raises(ValueError, match="finite"):
        encoder.encode(doc, torch.full_like(pixels, torch.nan), grid)
    expected = torch.cat(
        (
            hf(
                input_ids=doc[None],
                pixel_values=pixels,
                image_grid_thw=grid,
                mm_token_type_ids=doc[None].eq(config.image_token_id).long(),
            ).logits,
            hf(input_ids=text[None]).logits,
        ),
        dim=1,
    )
    ids = torch.cat((doc, text))[None]
    batch = Microbatch(
        ids,
        packed=PackedDocuments.from_lengths([len(doc), len(text)], "cpu"),
        images=(images, None),
    )
    prepared = prepare_microbatch(batch, None)
    with (
        reference_attention(),
        patch("loom.models.qwen3_5.attention.rms_norm", _norm),
    ):
        actual = model(ids, layout=prepared["layout"], images=prepared["images"])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
    mask = prepared["target_mask"]
    targets = prepared["target_ids"][mask]
    assert not targets.eq(config.image_token_id).any()
    for logits in (actual, expected):
        F.cross_entropy(logits[:, :-1][mask], targets).backward()
    for a, b, weight in factors:
        assert weight.grad is not None
        torch.testing.assert_close(a.grad, b.T @ weight.grad, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(b.grad, weight.grad @ a.T, atol=2e-6, rtol=1e-4)
