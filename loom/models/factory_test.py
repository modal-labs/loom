from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from .factory import PRESETS, build_model
from .moe import RoutedModel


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
            patch("loom.models.qwen3_5.loader.require_training_gpu"),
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
    model = build_model(name, device="meta", lora_rank=8)
    assert isinstance(model, RoutedModel)
    banks = model.expert_banks()
    assert banks
    for bank in banks:
        assert bank.expert_lora is not None
        assert bank.expert_lora.rank == 8
        assert all(p.requires_grad for p in bank.expert_lora.parameters())
