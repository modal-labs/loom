"""Stream Mistral consolidated shards, materializing only this rank's experts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.parallelism import owned_expert_range

from ..blockscaled import mxfp4_checkpoint_parts
from ..snapshot import prepare_snapshot
from .checkpoint import Mistral5Preset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Mistral5

INDEX = Mistral5Preset.weight_index


def _checkpoint_key(name: str, blocks: tuple[tuple[int, str], ...]) -> str:
    """Dense FFNs have their own offset. Shortcut MoEs use the mixer's offset."""
    if not name.startswith("layers."):
        return "output.weight" if name == "lm_head.weight" else name
    _, layer, path = name.split(".", 2)
    index, pattern = blocks[int(layer)]
    if pattern.endswith("-") and path.startswith(("ffn_", "mlp.")):
        index += 1
        path = path.replace("mlp.", "ffn.ffn.")
    path = path.removeprefix("mlp.")
    path = path.replace("_connection.read_logit", "_connection.reader.read_logit")
    path = path.replace("_connection.write_logit", "_connection.writer.write_logit")
    path = path.replace(
        "_connection.retention_logit", "_connection.writer.discount.retention_logit"
    )
    return f"layers.{index}.{path}"


@torch.no_grad()
def load_weights(model: Mistral5, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    from .moe import ShortcutMoE

    index = json.loads((directory / INDEX).read_text())["weight_map"]
    blocks = model.config.blocks
    # Both releases store the dense projections in BF16. Nano's extra
    # qscale_weight tensors are for requantizing those weights at inference.
    dense = {
        _checkpoint_key(name, blocks): name
        for name, param in model.named_parameters()
        if not isinstance(param, BlockScaledTensor)
    }
    parts = {}
    for (offset, _), layer in zip(blocks, model.decoder_layers(), strict=True):
        if isinstance(layer.mlp, ShortcutMoE):
            bank = layer.mlp.experts
            bank.to_empty(device=device)
            parts.update(
                mxfp4_checkpoint_parts(
                    bank, f"layers.{offset}.experts", "weight", "weight_scale"
                )
            )

    shards: dict[str, list[str]] = defaultdict(list)
    for key in (*dense, *parts):
        filename = index.get(key)
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Missing or invalid Mistral 5 shard for {key}")
        shards[filename].append(key)
    for filename, keys in shards.items():
        with safe_open(directory / filename, framework="pt", device="cpu") as shard:
            for key in keys:
                value = shard.get_tensor(key)
                if key in parts:
                    dst = parts[key]
                    if value.shape != dst.shape or value.dtype != dst.dtype:
                        raise ValueError(f"Invalid MXFP4 tensor {key}")
                    dst.copy_(value)
                else:
                    name = dense[key]
                    param = model.get_parameter(name)
                    if value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError(
                            f"Invalid Mistral 5 tensor {key}: {value.dtype} {value.shape}, expected {param.dtype} {param.shape}"
                        )
                    parent, _, leaf = name.rpartition(".")
                    setattr(
                        model.get_submodule(parent),
                        leaf,
                        nn.Parameter(value.to(device), requires_grad=False),
                    )


def build_mistral5(
    preset: Mistral5Preset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
    directory: Path | None = None,
) -> Mistral5:
    from .model import Mistral5

    if dtype != torch.bfloat16:
        raise ValueError("Mistral 5 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("Mistral 5 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("Mistral 5 requires Blackwell for MXFP4 experts")
    c = preset.config
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Mistral5(c, owned_expert_range(c.num_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    if snapshot := prepare_snapshot(
        model,
        preset,
        device,
        directory,
        extra_files=("consolidated*.safetensors", INDEX),
    ):
        load_weights(model, snapshot, device)
    return model.requires_grad_(False)
