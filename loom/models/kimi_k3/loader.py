"""Load Kimi's language model and just this EP rank's packed experts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.kernels.attention import AttentionBackend
from loom.parallelism import owned_expert_range

from .checkpoint import KimiConfig, KimiPreset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import KimiK3


@torch.no_grad()
def load_weights(
    model: KimiK3, directory: Path, device: torch.device, *, stage_dense: bool
) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    root = "language_model.model."
    dense = {
        "language_model.lm_head.weight"
        if name == "lm_head.weight"
        else root + name: name
        for name, param in model.named_parameters()
        if not isinstance(param, BlockScaledTensor)
    }
    parts = {}
    for i, block in enumerate(model.decoder_layers()):
        if block.block_sparse_moe is not None:
            bank = block.block_sparse_moe.experts
            bank.allocate(device)
            parts.update(
                bank.checkpoint_parts(
                    f"{root}layers.{i}.block_sparse_moe.experts",
                    "weight_packed",
                    "weight_scale",
                )
            )
    shards: dict[str, list[str]] = defaultdict(list)
    for key in (*dense, *parts):
        filename = index[key]
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid Kimi checkpoint shard {filename!r}")
        shards[filename].append(key)
    for filename, keys in shards.items():
        with safe_open(directory / filename, framework="pt", device="cpu") as shard:
            for key in keys:
                value = shard.get_tensor(key)
                if key in parts:
                    dst = parts[key]
                    if value.dtype != dst.dtype or value.shape != dst.shape:
                        raise ValueError(f"Invalid MXFP4 tensor {key}")
                    dst.copy_(value)
                    continue
                name = dense[key]
                param = model.get_parameter(name)
                if param.shape != value.shape or value.dtype not in (
                    torch.bfloat16,
                    torch.float32,
                ):
                    raise ValueError(f"Invalid Kimi tensor {key}")
                # The replicated BF16 decoder and local MXFP4 experts together
                # exceed one GB200 at EP16. Retain file-backed dense layers
                # until fully_shard moves and shards one block at a time.
                if not stage_dense or not name.startswith("layers."):
                    value = value.to(device)
                parent, _, leaf = name.rpartition(".")
                setattr(
                    model.get_submodule(parent),
                    leaf,
                    nn.Parameter(value, requires_grad=False),
                )


def build_kimi(
    preset: KimiPreset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
) -> KimiK3:
    from .model import KimiK3

    if dtype != torch.bfloat16:
        raise ValueError("Kimi K3 models require BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("Kimi K3 models require pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError(
                "Kimi K3 models require Blackwell for native MXFP4 experts"
            )
    # K3's published MLA uses 1e-6 for the two latent RMSNorms.
    c = (
        KimiConfig(index_topk=0, mla_norm_eps=1e-6)
        if preset.packed_attention == AttentionBackend.FA4
        else KimiConfig()
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = KimiK3(c, owned_expert_range(c.num_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type != "meta":
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(
                preset.checkpoint,
                revision=preset.revision,
                allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
            )
        )
        load_weights(
            model,
            directory,
            device,
            stage_dense=parallelism is not None and parallelism.fsdp > 1,
        )
    return model.requires_grad_(False)
