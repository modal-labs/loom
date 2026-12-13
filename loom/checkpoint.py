"""PEFT linear adapters and native GPT-OSS snapshots with shared expert factors."""

from __future__ import annotations

import errno
import json
from collections.abc import Mapping, Sized
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel

from .layers import LoRALinear
from .layers.expert_lora import ExpertLoRA

_PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors")
_EXPERT_FILES = ("loom_adapter_config.json", "loom_adapter.safetensors")
_EXPERT_FORMAT = "loom.gpt_oss_lora.v1"
_EXPERT_AXES = {
    "gate_proj": {"lora_A": None, "lora_B": 0},
    "up_proj": {"lora_A": None, "lora_B": 0},
    "down_proj": {"lora_A": 0, "lora_B": None},
}


def _slot_weights(
    layers: Mapping[str, LoRALinear], experts: Mapping[str, ExpertLoRA], slot: int
) -> dict[str, Tensor]:
    weights = {
        f"{path}.{key}.weight": getattr(layer.adapter_for_slot(slot), key).weight
        for path, layer in layers.items()
        if layer.adapter_for_slot(slot).lora_A.out_features
        for key in ("lora_A", "lora_B")
    }
    for path, layer in experts.items():
        bank = path.removesuffix(".expert_lora")
        factors = layer.adapter_for_slot(slot)
        if not factors.rank:
            continue
        for projection, axes in _EXPERT_AXES.items():
            for factor in axes:
                attr = (
                    f"{projection.removesuffix('_proj')}_{factor.removeprefix('lora_')}"
                )
                weights[f"{bank}.{projection}.{factor}.weight"] = getattr(factors, attr)
    return weights


def _adapter(
    model: nn.Module,
    base_model_name_or_path: str | None,
    revision: str | None,
    slot: int,
) -> tuple[dict[str, Any], dict[str, Tensor], tuple[str, str]]:
    if isinstance(model, DistributedDataParallel):
        model = model.module
    if (
        isinstance(model, FSDPModule)
        or getattr(model, "expert_parallel", None) is not None
    ):
        raise ValueError(
            "Adapter files require unsharded weights. Use TrainingState with "
            "torch.distributed.checkpoint on all ranks for FSDP or EP."
        )
    known_base = getattr(model, "base_model_name_or_path", None)
    known_revision = getattr(model, "base_model_revision", None)
    if (
        known_base
        and base_model_name_or_path is not None
        and known_base != base_model_name_or_path
    ):
        raise ValueError("base_model_name_or_path conflicts with the loaded base")
    if known_revision and revision is not None and known_revision != revision:
        raise ValueError("revision conflicts with the loaded base")
    base = known_base or base_model_name_or_path
    if not base:
        raise ValueError(
            "Supply base_model_name_or_path identifying the exact base weights"
        )

    layers = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    experts = {
        name: cast(ExpertLoRA, module)
        for name, module in model.named_modules()
        if name.endswith(".expert_lora")
    }
    if not (layers or experts):
        raise ValueError("Model has no Loom LoRA layers")
    bank_sizes = {m.num_adapters for m in (*layers.values(), *experts.values())}
    if len(bank_sizes) != 1:
        raise ValueError("adapter bank sizes differ across layers")
    num_adapters = bank_sizes.pop()
    if type(slot) is not int or not 0 <= slot < num_adapters:
        raise ValueError(f"adapter_slot must be in [0, {num_adapters})")
    active_dense = {
        path: layer.adapter_for_slot(slot)
        for path, layer in layers.items()
        if layer.adapter_for_slot(slot).lora_A.out_features
    }
    active_experts = {
        path: layer.adapter_for_slot(slot)
        for path, layer in experts.items()
        if layer.adapter_for_slot(slot).rank
    }
    dimensions = {
        (module.lora_A.out_features, module.lora_alpha)
        for module in active_dense.values()
    } | {(module.rank, module.lora_alpha) for module in active_experts.values()}
    if len(dimensions) != 1:
        raise ValueError(
            "Expected one shared rank and alpha for all active layers in the slot"
        )
    rank, alpha = dimensions.pop()
    if alpha != rank:
        raise ValueError("Loom's unscaled LoRA layers require lora_alpha equal to rank")

    # PEFT suffixes must identify exactly the selected modules. A numeric leaf
    # such as Sequential's '0' also matches decoder blocks and expert containers.
    inactive_names = {
        path.rsplit(".", 1)[-1]
        for path, _ in model.named_modules()
        if path not in active_dense
        and not {"extra_adapters", "expert_lora", "lora_A", "lora_B"}.intersection(
            path.split(".")
        )
    }
    targets = sorted(
        {
            path
            if path.rsplit(".", 1)[-1] in inactive_names
            else path.rsplit(".", 1)[-1]
            for path in active_dense
        }
    )
    config = {
        "base_model_name_or_path": base,
        "revision": known_revision or revision,
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": targets,
    }
    weights = _slot_weights(layers, experts, slot)
    if getattr(model, "lora_scope", None) == "all" or active_experts:
        layers_module = model.get_submodule("model.layers")
        assert isinstance(layers_module, Sized)
        depth = len(layers_module)
        expected = {f"model.layers.{i}.mlp.experts.expert_lora" for i in range(depth)}
        if active_experts.keys() != expected:
            raise ValueError(
                "Broad GPT-OSS snapshots require expert adapters in every layer"
            )
        expected_attention = {
            f"model.layers.{i}.self_attn.{target}"
            for i in range(depth)
            for target in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        if (
            getattr(model, "lora_scope", None) == "all"
            and active_dense.keys() != expected_attention
        ):
            raise ValueError(
                "Broad GPT-OSS snapshots require Q/K/V/O attention adapters"
            )
        exported = {id(param) for param in weights.values()}
        for other in range(num_adapters):
            if other != slot:
                exported.update(
                    id(param)
                    for param in _slot_weights(layers, experts, other).values()
                )
        if any(
            param.requires_grad and id(param) not in exported
            for param in model.parameters()
        ):
            raise ValueError(
                "The model has trainable parameters outside the broad GPT-OSS adapter"
            )
        config.update(
            format=_EXPERT_FORMAT,
            expert_axis=_EXPERT_AXES,
            target_modules=targets + [f"experts.{p}" for p in _EXPERT_AXES],
        )
        files = _EXPERT_FILES
    else:
        weights = {f"base_model.model.{key}": value for key, value in weights.items()}
        config.update(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            bias="none",
            lora_dropout=0.0,
            fan_in_fan_out=False,
            inference_mode=True,
        )
        files = _PEFT_FILES
    if any(param.is_meta for param in weights.values()):
        raise ValueError("Materialize the adapter parameters before checkpoint I/O")
    return config, weights, files


def _check_config(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    # Ordinary PEFT may reorder target_modules and omit fields with default values.
    actual = dict(actual)
    for key, value in expected.items():
        if key == "inference_mode":
            continue
        default = {"bias": "none", "fan_in_fan_out": False, "lora_dropout": 0.0}.get(
            key
        )
        if (
            key == "target_modules"
            and isinstance(actual.get(key), list)
            and all(isinstance(name, str) for name in actual[key])
        ):
            actual[key] = sorted(actual[key])
            value = sorted(value)
        if actual.get(key, default) != value:
            raise ValueError(
                f"Incompatible adapter {key}: expected {value!r}, got {actual.get(key)!r}"
            )
    for key in (
        "rank_pattern",
        "alpha_pattern",
        "use_dora",
        "use_rslora",
        "use_qalora",
        "lora_bias",
        "alora_invocation_tokens",
        "modules_to_save",
        "layer_replication",
        "target_parameters",
        "trainable_token_indices",
        "arrow_config",
    ):
        if actual.get(key):
            raise ValueError(f"Unsupported adapter configuration {key}")
    if actual.get("init_lora_weights", True) not in (True, False, "gaussian"):
        raise ValueError("Unsupported adapter init_lora_weights for an unchanged base")


def save_adapter(
    model: nn.Module,
    directory: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
) -> None:
    """Save one unmerged adapter slot, using the native format for GPT-OSS expert factors.

    Use a new/empty directory or an existing matching snapshot. The caller supplies
    the base identity for custom models. Pretrained presets provide their own.
    """
    from safetensors.torch import save_file

    config, params, (config_name, weights_name) = _adapter(
        model, base_model_name_or_path, revision, adapter_slot
    )
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.detach().cpu().contiguous() for key, value in params.items()}
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp)
        (staging / config_name).write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, staging / weights_name, metadata={"format": "pt"})
        try:
            staging.rename(directory)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            # Readers of an existing snapshot see either complete set of weights.
            current = json.loads((directory / config_name).read_text())
            _check_config(current, config)
            (staging / weights_name).replace(directory / weights_name)


@torch.no_grad()
def load_adapter(
    model: nn.Module,
    directory: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
) -> None:
    """Restore one adapter slot in place after validating the snapshot and base identity."""
    from safetensors.torch import load_file

    config, params, (config_name, weights_name) = _adapter(
        model, base_model_name_or_path, revision, adapter_slot
    )
    directory = Path(directory)
    if not (directory / config_name).is_file() and any(
        (directory / name).is_file() for name in (_PEFT_FILES[0], _EXPERT_FILES[0])
    ):
        raise ValueError("Snapshot requires a model with the matching LoRA scope")
    _check_config(json.loads((directory / config_name).read_text()), config)
    state = load_file(directory / weights_name)
    if state.keys() != params.keys():
        raise ValueError(
            f"Adapter tensor keys differ: {sorted(state.keys() ^ params.keys())}"
        )
    for key, param in params.items():
        value = state[key]
        if value.shape != param.shape or not value.is_floating_point():
            raise ValueError(
                f"Incompatible adapter tensor {key}: {value.shape}, {value.dtype}"
            )
    for key, param in params.items():
        param.copy_(state[key])
