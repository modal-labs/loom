"""Single-adapter PEFT snapshots. Tensor names follow the original model's module tree."""

import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .layers import LoRALinear


_CONFIG = "adapter_config.json"
_WEIGHTS = "adapter_model.safetensors"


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
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": targets,
        "bias": "none",
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    weights = {
        f"base_model.model.{path}.{key}.weight": getattr(layer, key).weight
        for path, layer in layers.items()
        for key in ("lora_A", "lora_B")
    }
    if any(param.is_meta for param in weights.values()):
        raise ValueError("Materialize the adapter parameters before checkpoint I/O")
    return config, weights


def _check_config(actual, expected):
    # Ordinary PEFT may reorder target_modules and omit fields with default values.
    actual = dict(actual)
    targets = actual.get("target_modules")
    if isinstance(targets, list) and all(isinstance(name, str) for name in targets):
        actual["target_modules"] = sorted(targets)
    for key, value in expected.items():
        if key == "inference_mode":
            continue
        default = {"bias": "none", "fan_in_fan_out": False, "lora_dropout": 0.0}.get(
            key
        )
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
    """Write adapter_model.safetensors and adapter_config.json for one unmerged adapter.

    Use a new/empty directory or an existing matching snapshot. The caller supplies
    the base identity for custom models. Pretrained presets provide their own.
    """
    from safetensors.torch import save_file

    config, params = _adapter(model, base_model_name_or_path, revision)
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.detach().cpu().contiguous() for key, value in params.items()}
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp)
        (staging / _CONFIG).write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, staging / _WEIGHTS, metadata={"format": "pt"})
        try:
            staging.rename(directory)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            # Readers of an existing snapshot see either complete set of weights.
            current = json.loads((directory / _CONFIG).read_text())
            _check_config(current, config)
            (staging / _WEIGHTS).replace(directory / _WEIGHTS)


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

    config, params = _adapter(model, base_model_name_or_path, revision)
    directory = Path(directory)
    _check_config(json.loads((directory / _CONFIG).read_text()), config)
    state = load_file(directory / _WEIGHTS)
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
