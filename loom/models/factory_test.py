from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from loom.parallelism import Parallelism

from .factory import PRESETS, build_model


def test_presets_import_without_triton() -> None:
    # Data preparation reads tokenizer metadata before building any model.
    # Start fresh because other tests import Triton during collection.
    code = """
import sys
sys.modules["triton"] = None
from loom.models import PRESETS
assert PRESETS
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_build_uses_the_registered_preset() -> None:
    from .gpt_oss.checkpoint import GptOssPreset
    from .gpt_oss.model import GptOss

    preset = GptOssPreset(
        "test/small", "local", num_hidden_layers=1, num_local_experts=4
    )
    with patch.dict(PRESETS, {"small": preset}):
        model = build_model("small", device="meta")
    assert isinstance(model, GptOss)
    assert len(model.decoder_layers()) == 1
    assert model.expert_banks()[0].total_experts == 4


def test_custom_factory_uses_the_loom_model_protocol() -> None:
    with pytest.raises(TypeError, match="must return a loom.models.Model"):
        build_model("torch.nn:Identity", device="cpu")

    model = build_model(
        "loom._testing:build_test_gpt_oss",
        device="meta",
        dtype=torch.float32,
        lora_rank=2,
        num_adapters=2,
        parallelism=Parallelism(num_gpus=2, cp=2),
    )
    assert model.lm_head.weight.is_meta and model.lm_head.weight.dtype == torch.float32
    assert model.num_adapters == 2


def test_directory_requires_a_pretrained_preset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="weights='pretrained'"):
        build_model("qwen3-4b", directory=tmp_path)
    with pytest.raises(ValueError, match="only for model presets"):
        build_model("custom:factory", weights="pretrained", directory=tmp_path)


def test_missing_snapshot_never_falls_back_to_the_hub(tmp_path: Path) -> None:
    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError):
        with pytest.raises(ValueError, match="local checkpoint directory"):
            build_model(
                "gpt-oss-20b", weights="pretrained", directory=tmp_path / "missing"
            )
        with (
            patch("loom.models.snapshot.require_training_gpu"),
            pytest.raises(FileNotFoundError, match="model.safetensors.index.json"),
        ):
            build_model(
                "qwen3.5-4b", device="cpu", weights="pretrained", directory=tmp_path
            )


@pytest.mark.parametrize(
    "name",
    [
        "qwen3.5-4b",
        "qwen4-35b-a3b",
        "inkling-2-mini",
        "glm-5.3",
        "glm-5.4",
        "deepseek-v4.1-flash",
        "kimi-k2.6-nvfp4",
        "kimi-k3",
        "muse-glimmer-1.5",
    ],
)
def test_local_preset_records_directory_without_hub_revision(
    name: str, tmp_path: Path
) -> None:
    model = build_model(name, device="meta", weights="pretrained", directory=tmp_path)
    assert model.base_model_name_or_path == str(tmp_path)
    assert not hasattr(model, "base_model_revision")


@pytest.mark.parametrize(
    "name", [name for name, preset in PRESETS.items() if preset.has_experts]
)
def test_default_lora_adapts_all_routed_experts(name: str) -> None:
    from .moe import ExpertBank

    model = build_model(name, device="meta", lora_rank=8)
    banks = [m for m in model.modules() if isinstance(m, ExpertBank)]
    assert banks and all(bank.expert_lora is not None for bank in banks)
