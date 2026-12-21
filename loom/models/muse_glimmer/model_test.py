from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from transformers import (
    AutoModel,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
)

from loom import LoRAConfig, Parallelism
from loom._testing import small_muse_glimmer_config
from loom.checkpoint import save_adapter
from loom.models import build_model
from loom.models.vision import VisionEncoder
from loom.multimodal import ImageBatch

from .loader import load_weights
from .model import MuseGlimmer

NAME = "muse-glimmer-1.5"
type Models = tuple[MuseGlimmer, MuseGlimmerForConditionalGeneration]


def test_pinned_preset() -> None:
    model = build_model(NAME, device="meta", weights="pretrained")
    assert isinstance(model, MuseGlimmer)
    assert model.base_model_name_or_path == "meta-models/Muse-Glimmer-1.5-30B"
    assert model.max_seq_len == 1_048_576
    assert sum(p.numel() for p in model.parameters()) == 27_854_780_928
    assert [
        (layer.self_attn.sliding_window, layer.self_attn.use_rope)
        for layer in model.decoder_layers()
    ] == ([(2048, True)] * 3 + [(None, False)]) * 13
    with pytest.raises(ValueError, match="EP1"):
        build_model(NAME, device="meta", parallelism=Parallelism(num_gpus=2, ep=2))


@pytest.fixture
def models(tmp_path: Path) -> Models:
    """Load the same tiny multimodal checkpoint in Transformers and Loom."""
    torch.manual_seed(43)
    text = small_muse_glimmer_config()
    text.final_logit_softcapping = 0.05  # Exercise the nonlinear region at tiny width.
    config = MuseGlimmerConfig(
        text_config=text,
        image_token_id=120,
        vision_config=dict(
            patch_size=2,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            pos_emb_height=4,
            pos_emb_width=4,
            use_ij_pos_encoding=True,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        ),
        projector_hidden_size=32,
        out_hidden_size=64,
    )
    hf = MuseGlimmerForConditionalGeneration(config)
    hf.model.language_model.set_attn_implementation("eager")
    for name, p in hf.named_parameters():
        if "layernorm.weight" in name:
            torch.nn.init.normal_(p, std=0.1)
    hf.save_pretrained(tmp_path, max_shard_size="200KB")
    model = MuseGlimmer(text, device="meta", dtype=torch.float32)
    load_weights(model, tmp_path, torch.device("cpu"))
    return model, hf


def test_bf16_decoder_matches_transformers() -> None:
    torch.manual_seed(521)
    config = small_muse_glimmer_config()
    hf = AutoModel.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    model = MuseGlimmer(config, device="cpu", dtype=torch.bfloat16)
    model.backbone.load_state_dict(hf.state_dict())
    ids = torch.randint(1, config.vocab_size, (2, 17))
    actual, expected = model.forward_hidden(ids), hf(ids).last_hidden_state
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(actual)
    actual.backward(dy)
    expected.backward(dy)
    for name, p in model.backbone.named_parameters():
        torch.testing.assert_close(
            p.grad, hf.get_parameter(name).grad, atol=0, rtol=0, msg=name
        )


def test_chunked_sft(models: Models) -> None:
    from loom.layers.head import _HeadLoss

    model, hf = models
    ids = torch.arange(1, 23).view(2, 11)
    logits = hf(ids).logits
    torch.testing.assert_close(model(ids), logits)
    scores = -F.cross_entropy(
        logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none"
    )
    torch.testing.assert_close(model(ids, head_chunk_size=7), scores)
    loss = model(
        ids,
        head_chunk_size=7,
        head_loss=_HeadLoss(lambda lp, _: -lp.sum(), scale=1 / scores.numel()),
    )
    torch.testing.assert_close(loss, -scores.mean())
    loss.backward()
    (-scores.mean()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None
        torch.testing.assert_close(p.grad, hf.get_parameter(name).grad, msg=name)


def test_attention_only_peft(models: Models, tmp_path: Path) -> None:
    from peft import PeftModel

    model, hf = models
    model.attach_adapters((LoRAConfig(4, train_mlp=False, train_unembed=False),))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    save_adapter(model, tmp_path / "adapter", base_model_name_or_path=str(tmp_path))
    loaded = PeftModel.from_pretrained(hf, tmp_path / "adapter").eval()
    # The vision tower also has Q/K/V projections and the MLP has a gate_proj.
    targets = [k for k in hf.state_dict() if "lora_A" in k]
    assert any("self_attn.gate_proj" in k for k in targets)
    assert all("self_attn" in k for k in targets)
    ids = torch.arange(1, 12)[None]
    torch.testing.assert_close(loaded(ids).logits, model(ids))


def test_still_image(models: Models, tmp_path: Path) -> None:
    model, hf = models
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
    encoder = VisionEncoder(NAME, "cpu", directory=tmp_path)
    rgb = torch.randint(256, (3, 8, 16), dtype=torch.uint8)
    ids, image = encoder.encode(torch.tensor([1, 120, 2]), rgb)
    assert ids.tolist() == [1, 200080, 120, 120, 200081, 2]
    ids[1], ids[-2] = 118, 119  # Stand-ins for the delimiters in the tiny vocabulary.
    assert not image.features.requires_grad

    # A 2×4 grid samples the 4×4 learned table midway between adjacent rows.
    hf.model.vision_tower.bfloat16()
    hf.model.vision_adapter.bfloat16()
    hf.model.vision_projection.bfloat16()
    pixels = F.interpolate(rgb[None], (4, 8), mode="lanczos", antialias=True)
    patches = F.unfold((pixels.float() - 127.5) / 127.5, 2, stride=2)[0].T.repeat(1, 2)
    starts = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11])
    expected = hf.model.get_image_features(
        patches,
        torch.tensor([[1, 2, 4]]),
        interp_indices=torch.stack((starts, starts + 4), dim=1),
        interp_weights=torch.full((8, 2), 0.5),
    )
    torch.testing.assert_close(image.features, expected.pooler_output[0])
    batch = ImageBatch.pack((image,), ids[None], None)
    torch.testing.assert_close(
        model(ids[None], images=batch),
        hf(ids[None], mm_encoder_outputs={"image": expected}).logits,
    )
