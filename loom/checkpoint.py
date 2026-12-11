"""PEFT linear adapters and native GPT-OSS snapshots with shared expert factors."""

import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .layers import LoRALinear


_PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors")
_EXPERT_FILES = ("loom_adapter_config.json", "loom_adapter.safetensors")
_EXPERT_FORMAT = "loom.gpt_oss_lora.v1"
_EXPERT_AXES = {
    "gate_proj": {"lora_A": None, "lora_B": 0},
    "up_proj": {"lora_A": None, "lora_B": 0},
    "down_proj": {"lora_A": 0, "lora_B": None},
}


def _adapter(model, base_model_name_or_path, revision):
    if isinstance(model, DistributedDataParallel):
        model = model.module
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
    if not layers:
        raise ValueError("Model has no Loom LoRA layers")
    dimensions = {(m.lora_A.out_features, m.lora_alpha) for m in layers.values()}
    if len(dimensions) != 1:
        raise ValueError("Expected one shared rank and alpha for all LoRA layers")
    rank, alpha = dimensions.pop()
    if alpha != rank:
        raise ValueError("Loom's unscaled LoRA layers require lora_alpha equal to rank")
    targets = sorted({path.rsplit(".", 1)[-1] for path in layers})
    config = {
        "base_model_name_or_path": base,
        "revision": known_revision or revision,
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": targets,
    }
    weights = {
        f"{path}.{key}.weight": getattr(layer, key).weight
        for path, layer in layers.items()
        for key in ("lora_A", "lora_B")
    }
    experts = {
        name: module
        for name, module in model.named_modules()
        if name.endswith(".expert_lora")
    }
    if getattr(model, "lora_scope", None) == "all" or experts:
        expected = {
            f"model.layers.{i}.mlp.experts.expert_lora"
            for i in range(len(model.model.layers))
        }
        if experts.keys() != expected:
            raise ValueError(
                "Broad GPT-OSS snapshots require expert adapters in every layer"
            )
        expected_attention = {
            f"model.layers.{i}.self_attn.{target}"
            for i in range(len(model.model.layers))
            for target in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        if layers.keys() != expected_attention:
            raise ValueError(
                "Broad GPT-OSS snapshots require Q/K/V/O attention adapters"
            )
        for path, layer in experts.items():
            if layer.rank != rank or layer.lora_alpha != alpha:
                raise ValueError(f"Incompatible expert adapter rank or alpha at {path}")
            bank = path.removesuffix(".expert_lora")
            for projection, axes in _EXPERT_AXES.items():
                for factor in axes:
                    key = f"{bank}.{projection}.{factor}.weight"
                    attr = f"{projection.removesuffix('_proj')}_{factor.removeprefix('lora_')}"
                    weights[key] = getattr(layer, attr)
        exported = {id(param) for param in weights.values()}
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


def _check_config(actual, expected):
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
) -> None:
    """Save an unmerged adapter, using the native Loom format for GPT-OSS expert factors.

    Use a new/empty directory or an existing matching snapshot. The caller supplies
    the base identity for custom models. Pretrained presets provide their own.
    """
    from safetensors.torch import save_file

    config, params, (config_name, weights_name) = _adapter(
        model, base_model_name_or_path, revision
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
) -> None:
    """Restore adapter parameters in place after validating identity, settings, keys and shapes."""
    from safetensors.torch import load_file

    config, params, (config_name, weights_name) = _adapter(
        model, base_model_name_or_path, revision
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
