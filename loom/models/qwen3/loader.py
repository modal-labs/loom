"""Build dense Qwen3 models from BF16 or block FP8 checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import Qwen3Config

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.linear import FP8BlockLinear
from loom.numerics import DType

from ..base import BuildOptions
from .checkpoint import PRESETS
from .model import Qwen3


def fp8_model(
    config: Qwen3Config,
    device: torch.device,
    checkpoint: str | Path,
    revision: str | None = None,
) -> Qwen3:
    """Install packed linears on a meta decoder before reading any weights."""
    quant = config.quantization_config
    if (
        quant.get("fmt", "e4m3") != "e4m3"
        or quant.get("weight_block_size") != [128, 128]
        or quant.get("activation_scheme", "dynamic") != "dynamic"
    ):
        raise ValueError("Qwen3 FP8 requires dynamic E4M3 with 128x128 weight blocks")
    model = Qwen3(config, device="meta", dtype=torch.bfloat16)
    for name, layer in tuple(model.named_modules()):
        if not isinstance(layer, nn.Linear) or name == "lm_head":
            continue
        n, k = layer.weight.shape
        if layer.bias is not None or n % 128 or k % 128:
            raise ValueError(f"Unsupported Qwen3 FP8 projection {name}")
        weight = BlockScaledTensor(
            torch.empty((n, k), device="meta", dtype=torch.float8_e4m3fn),
            torch.empty((n // 128, k // 128), device="meta", dtype=torch.float32),
            format=DType.FP8_BLOCK,
        )
        model.set_submodule(name, FP8BlockLinear(weight))
    model.requires_grad_(False)
    if device.type != "meta":
        model.load_safetensors(checkpoint, device, revision=revision, strict_dtype=True)
    return model


def load_pretrained(
    checkpoint: str | Path,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    revision: str | None = None,
) -> Qwen3:
    """Load a local safetensors checkpoint or a pinned Hub revision."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        str(checkpoint),
        revision=revision,
        local_files_only=revision is None,
        use_cache=False,
    )
    if not isinstance(config, Qwen3Config):
        raise ValueError("Expected a dense Qwen3 checkpoint")
    if quant := getattr(config, "quantization_config", None):
        if not isinstance(quant, dict) or quant.get("quant_method") != "fp8":
            raise ValueError("Qwen3 only supports FP8 checkpoint quantization")
        if dtype != torch.bfloat16:
            raise ValueError("Qwen3 FP8 requires BF16 activations")
        model = fp8_model(config, torch.device(device), checkpoint, revision)
    else:
        model = Qwen3(config, device="meta", dtype=dtype)
        model.load_safetensors(checkpoint, torch.device(device), revision=revision)
    model.base_model_name_or_path = str(checkpoint)
    if revision is not None:
        model.base_model_revision = revision
    return model.train()


def build_qwen3(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
    *,
    directory: Path | None = None,
) -> Qwen3:
    return PRESETS[name].build(
        BuildOptions(
            device=torch.device(device),
            dtype=dtype,
            weights=weights,
            directory=directory,
        )
    )
