from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from loom import LoRAConfig, Parallelism
from loom._testing import (
    small_muse_glimmer_config,
    small_muse_glimmer_multimodal_config,
)
from loom.checkpoint import save_adapter
from loom.models import PRESETS, build_model

from .checkpoint import MuseGlimmerPreset
from .loader import load_weights
from .model import MuseGlimmer

NAME = "muse-glimmer-1.5"


def test_pinned_preset() -> None:
    preset = PRESETS[NAME]
    assert preset.supports_full_finetuning and not preset.has_experts
    model = build_model(NAME, device="meta", weights="pretrained")
    assert isinstance(model, MuseGlimmer)
    assert model.base_model_name_or_path == "meta-models/Muse-Glimmer-1.5-30B"
    assert model.base_model_revision == preset.revision
    assert model.max_seq_len == 1_048_576
    assert model.pad_token_id == 200018
    assert sum(p.numel() for p in model.parameters()) == 27_854_780_928
    assert all(p.is_meta and p.requires_grad for p in model.parameters())
    assert [
        (layer.self_attn.sliding_window, layer.self_attn.use_rope)
        for layer in model.decoder_layers()
    ] == ([(2048, True)] * 3 + [(None, False)]) * 13

    with pytest.raises(ValueError, match="EP1"):
        build_model(NAME, device="meta", parallelism=Parallelism(num_gpus=2, ep=2))


def test_sharded_language_model_and_peft_targets(tmp_path: Path) -> None:
    from peft import PeftModel
    from transformers import MuseGlimmerForConditionalGeneration

    torch.manual_seed(10)
    config = small_muse_glimmer_config()
    source = MuseGlimmer(config, device="cpu", dtype=torch.float32)
    state = source.state_dict()
    head = "lm_head.weight"
    save_file({head: state.pop(head)}, tmp_path / "head.safetensors")
    save_file(state, tmp_path / "text.safetensors")
    index = dict.fromkeys(state, "text.safetensors")
    index[head] = "head.safetensors"
    index["model.vision_tower.layers.0.attn.q_proj.weight"] = "absent.safetensors"
    manifest = tmp_path / "model.safetensors.index.json"
    manifest.write_text(json.dumps({"weight_map": index}))

    with (
        patch.object(MuseGlimmerPreset, "config", return_value=config),
        patch("loom.models.muse_glimmer.loader.require_training_gpu"),
        patch("huggingface_hub.snapshot_download", side_effect=AssertionError),
    ):
        model = build_model(
            NAME,
            device="cpu",
            dtype=torch.float32,
            weights="pretrained",
            directory=tmp_path,
            lora_adapters=[LoRAConfig(4, train_mlp=False)],
        )
    assert isinstance(model, MuseGlimmer)
    ids = torch.arange(1, 12)[None]
    torch.testing.assert_close(model(ids), source(ids))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.02)
    save_adapter(model, tmp_path / "adapter")
    targets = json.loads((tmp_path / "adapter/adapter_config.json").read_text())[
        "target_modules"
    ]
    for proj in ("q_proj", "k_proj", "v_proj", "gate_proj"):
        assert proj not in targets
        assert f"model.language_model.layers.0.self_attn.{proj}" in targets

    hf = MuseGlimmerForConditionalGeneration(
        small_muse_glimmer_multimodal_config(config)
    )
    hf.set_attn_implementation("eager")
    hf.load_state_dict(source.state_dict(), strict=False)
    loaded = PeftModel.from_pretrained(hf, tmp_path / "adapter").eval()
    assert not any("lora_" in k for k in hf.model.vision_tower.state_dict())
    torch.testing.assert_close(loaded(ids).logits, model(ids))

    index[head] = "../head.safetensors"
    manifest.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="shard name"):
        load_weights(source, tmp_path, torch.device("cpu"))
    del index[head]
    manifest.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match=head):
        load_weights(source, tmp_path, torch.device("cpu"))
