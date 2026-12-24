"""GLM-5 and DeepSeek V4.1 Flash checkpoint selection and adapter paths."""

from __future__ import annotations

import json
import re
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.deepseek_v41.checkpoint import DeepseekV41Config
from loom.models.deepseek_v41.model import DeepseekV41
from loom.models.glm5.checkpoint import Glm5Preset
from loom.models.glm5.model import Glm5
from loom.parallelism import Parallelism

from . import routed
from .model import _load, _load_policy

NAMES = ["glm-5.3-flash", "glm-5.4", "deepseek-v4.1-flash"]


def _snapshot(name: str, directory: Path, **changes: object) -> None:
    preset = PRESETS[name]
    known = preset.config() if isinstance(preset, Glm5Preset) else DeepseekV41Config()
    text: dict[str, Any] = asdict(known) | changes
    text.pop("activation", None)
    if "compress_ratios" in text:
        text["compress_ratios"] += (0, 0, 0)
    kind = {v: k for k, v in routed.PRESET_BY_TYPE.items()}[name]
    (directory / "config.json").write_text(
        json.dumps({"model_type": kind, "text_config": text})
    )


@pytest.mark.parametrize("name", NAMES)
def test_routed_official_and_local_policy(name: str, tmp_path: Path) -> None:
    _snapshot(name, tmp_path)
    device = torch.device("meta")
    args = Namespace(
        ref_load=tmp_path,
        lora_adapter_path=None,
        multi_lora=False,
        lora_rank=4,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_type="canonical_lora",
        lora_A_init_method="kaiming",
        backend=Namespace(
            world_size=2,
            context_parallel_size=2,
            expert_model_parallel_size=2,
            dp_replicate_size=1,
        ),
    )
    for checkpoint in (PRESETS[name].checkpoint, tmp_path):
        args.hf_checkpoint = checkpoint
        reference = _load_policy(args, device, reference=True)
        assert isinstance(reference, (Glm5, DeepseekV41))
        assert not any(p.requires_grad for p in reference.parameters())
        groups = routed.trainable(reference)
        args.hf_lora_targets = sorted(groups["attn"] | groups["mlp"])
        model = _load_policy(args, device, reference=False)
        assert isinstance(model, (Glm5, DeepseekV41))
        assert model.lora_adapters == (LoRAConfig(4, train_unembed=False),)
        assert {
            re.sub(r"\.\d+\.", ".*.", path, count=1) for path in model.lora_targets
        } == set(args.hf_lora_targets)
        assert all(bank.expert_lora is None for bank in model.expert_banks())

    args.hf_lora_targets = args.hf_lora_targets[1:]
    with pytest.raises(ValueError, match="every"):
        _load_policy(args, device, reference=False)
    _snapshot(name, tmp_path, hidden_size=64)
    with pytest.raises(ValueError, match="hidden_size"):
        _load(tmp_path, device, layout=Parallelism())


@pytest.mark.parametrize(
    ("name", "frozen"),
    [
        ("glm-5.3-flash", "model.language_model.layers.*.self_attn.b_proj"),
        ("deepseek-v4.1-flash", "layers.*.ffn.experts.*.w1"),
    ],
)
def test_miles_groups_resolve_to_trainable_paths(
    name: str, frozen: str, tmp_path: Path
) -> None:
    miles = pytest.importorskip("miles.utils.hf_utils.config")
    _snapshot(name, tmp_path)
    config = miles.load_hf_config(str(tmp_path))
    model = _load(tmp_path, torch.device("meta"), layout=Parallelism())
    assert isinstance(model, (Glm5, DeepseekV41))
    groups = routed.trainable(model)
    args = Namespace(
        target_modules="attn,mlp",
        exclude_modules="*.mlp.experts.*,*.self_attn.kv_b_proj",
    )
    assert set(routed.resolve_targets(args, config)) == groups["attn"] | groups["mlp"]
    args.target_modules = frozen
    with pytest.raises(ValueError, match="cannot train"):
        routed.resolve_targets(args, config)
