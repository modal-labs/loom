"""GLM-5 and DeepSeek V4.1 Flash checkpoints and LoRA targets under Miles."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import fields
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import torch
from torch import nn

from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.deepseek_v41.checkpoint import DeepseekV41Config, DeepseekV41Preset
from loom.models.deepseek_v41.loader import build_deepseek
from loom.models.deepseek_v41.model import DeepseekV41
from loom.models.glm5.checkpoint import Glm5Preset
from loom.models.glm5.loader import build_glm5
from loom.models.glm5.model import Glm5
from loom.parallelism import Parallelism

type Routed = Glm5 | DeepseekV41
type RoutedPreset = Glm5Preset | DeepseekV41Preset

# The DeepSeek releases share one text decoder.
PRESET_BY_TYPE = {
    "glm_loop": "glm-5.4",
    "glm_moe_dsa": "glm-5.3",
    "glm5_next": "glm-5.3-flash",
    "deepseek_v41": "deepseek-v4.1-flash",
}


def _same(known: object, value: object) -> bool:
    if isinstance(known, dict):
        return isinstance(value, dict) and all(
            _same(item, value.get(key)) for key, item in known.items()
        )
    return known == (tuple(value) if isinstance(value, list) else value)


def local_preset(directory: Path) -> RoutedPreset | None:
    """Match a local snapshot to its preset. None for other model families."""
    raw = json.loads((directory / "config.json").read_text())
    name = PRESET_BY_TYPE.get(raw.get("model_type"))
    if name is None:
        return None
    preset = PRESETS[name]
    assert isinstance(preset, (Glm5Preset, DeepseekV41Preset))
    known = preset.config() if isinstance(preset, Glm5Preset) else DeepseekV41Config()
    text = raw.get("text_config", raw)
    for field in fields(known):
        if field.name not in text:
            continue
        value = text[field.name]
        if field.name == "compress_ratios":
            # The release lists its MTP layers after the decoder's.
            value = value[: known.num_hidden_layers]
        if not _same(getattr(known, field.name), value):
            raise ValueError(
                f"Local {name} config differs from the Loom preset in {field.name}"
            )
    return preset


def build(
    preset: RoutedPreset,
    device: torch.device,
    layout: Parallelism,
    directory: Path | None = None,
) -> Routed:
    if isinstance(preset, Glm5Preset):
        return build_glm5(
            preset, device, torch.bfloat16, "pretrained", layout, directory
        )
    return build_deepseek(
        preset, device, torch.bfloat16, "pretrained", layout, directory
    )


def trainable(model: Routed) -> dict[str, set[str]]:
    """HF paths of the projections Loom adapts, by Miles target group."""
    groups: dict[str, set[str]] = {
        "attn": set(),
        "mlp": set(),
        # The DeepSeek release names its output projection head.
        "unembed": {"lm_head"} if isinstance(model, Glm5) else set(),
    }
    patterns = {"attn": model.lora_attention_targets, "mlp": model.lora_mlp_targets}
    for path, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        for group, names in patterns.items():
            if any(fnmatchcase(path, "*." + name) for name in names):
                groups[group].add(re.sub(r"\.\d+\.", ".*.", path, count=1))
    return groups


def _selection(groups: dict[str, set[str]], targets: Iterable[str]) -> dict[str, bool]:
    selected = set(targets)
    if unknown := selected.difference(*groups.values()):
        raise ValueError(f"Loom cannot train LoRA targets {sorted(unknown)}")
    for name, paths in groups.items():
        if selected & paths not in (set(), paths):
            raise ValueError(f"Loom LoRA requires every {name} projection or none")
    return {name: bool(selected & paths) for name, paths in groups.items()}


def resolve_targets(args: Any, config: Any) -> list[str]:
    """Narrow Miles' target groups to the projections Loom adapts."""
    from miles.utils.lora.hf_lora_targets import (
        exclude_hf_lora_targets,
        get_hf_lora_targets,
        parse_lora_targets,
    )
    from miles.utils.lora.utils import matches_lora_target

    layout = get_hf_lora_targets(config.to_dict())
    model = DeepseekV41 if config.model_type == "deepseek_v41" else Glm5
    groups = {
        "attn": [
            path
            for path in layout.attention
            if path.split("*.", 1)[1] in model.lora_attention_targets
        ],
        # Neither Megatron nor SGLang adapts these routed expert banks.
        "mlp": [path for path in layout.mlp if ".experts." not in path],
        "unembed": [path for path in layout.unembed if path == "lm_head"],
    }
    selected: list[str] = []
    for target in parse_lora_targets(args.target_modules) or ["attn", "mlp"]:
        paths = groups.get(target) or [
            path
            for group in groups.values()
            for path in group
            if matches_lora_target(path, target)
        ]
        if not paths:
            raise ValueError(
                f"Loom cannot train {config.model_type} LoRA target {target!r}"
            )
        selected += paths
    selected = exclude_hf_lora_targets(
        list(dict.fromkeys(selected)),
        parse_lora_targets(args.exclude_modules) or [],
        reject_partial=True,
    )
    _selection({name: set(paths) for name, paths in groups.items()}, selected)
    return selected


def lora_config(args: Any, model: Routed) -> LoRAConfig:
    use = _selection(trainable(model), args.hf_lora_targets or ())
    return LoRAConfig(
        rank=args.lora_rank,
        train_attn=use["attn"],
        train_mlp=use["mlp"],
        train_unembed=use["unembed"],
        alpha=args.lora_alpha,
    )
