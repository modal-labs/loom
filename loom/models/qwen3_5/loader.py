"""Stream the text decoder directly from indexed Hugging Face checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

from loom.hardware import require_training_gpu

from .checkpoint import HybridPreset
from .model import Qwen3_5
from .moe import Experts

if TYPE_CHECKING:
    from loom.parallelism import Parallelism


@torch.no_grad()
def load_weights(model: Qwen3_5, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    by_file: dict[str, list[str]] = {}
    tensors = dict(model.state_dict(keep_vars=True))
    tied = model.backbone.config.tie_word_embeddings
    if tied:
        del tensors["lm_head.weight"]
    pieces = model.checkpoint_parts(device)
    for key in pieces:
        tensors.pop(key)
    shards = {name: part for parts in pieces.values() for name, part in parts.items()}
    for key in (*tensors, *shards):
        if key not in index:
            raise ValueError(f"Missing Qwen text checkpoint tensor {key}")
        shard = index[key]
        if not shard or Path(shard).name != shard:
            raise ValueError(f"Invalid Qwen shard name {shard}")
        by_file.setdefault(shard, []).append(key)
    for shard, keys in by_file.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            for key in keys:
                prefix, name = key.rsplit(".", 1)
                owner = model.get_submodule(prefix) if key in tensors else None
                if isinstance(owner, Experts):
                    owner.load_projection(name, reader.get_slice(key), device=device)
                    continue
                tensor = reader.get_tensor(key)
                expected = tensors[key] if key in tensors else shards[key]
                if (
                    tensor.shape != expected.shape
                    or tensor.is_floating_point() != expected.is_floating_point()
                ):
                    raise ValueError(
                        f"Invalid Qwen tensor {key}: {tensor.shape}, {tensor.dtype}"
                    )
                if owner is None:
                    expected.copy_(tensor)
                    continue
                # Preserve FP32 decay and normalization vectors where supplied.
                dtype = tensor.dtype if tensor.ndim == 1 else expected.dtype
                value = tensor.to(device=device, dtype=dtype)
                if isinstance(expected, nn.Parameter):
                    value = nn.Parameter(value, requires_grad=False)
                setattr(owner, name, value)
    if tied:
        model.lm_head.weight = model.backbone.embed_tokens.weight
    if pieces and dist.is_initialized():
        # Only the host's writer loaded the split tensors into shared memory.
        dist.barrier()


def build_hybrid(
    preset: HybridPreset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    *,
    parallelism: Parallelism | None = None,
    directory: Path | None = None,
) -> Qwen3_5:
    if dtype != torch.bfloat16:
        raise ValueError("Hybrid Qwen requires BF16 activations")
    if device.type != "meta":
        require_training_gpu(device)
        if weights != "pretrained":
            raise ValueError("Hybrid Qwen requires --weights pretrained")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = preset.build(parallelism)
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = str(directory) if directory else preset.checkpoint
    if directory is None:
        model.base_model_revision = preset.revision
    if device.type != "meta":
        if directory is None:
            from huggingface_hub import snapshot_download

            directory = Path(
                snapshot_download(
                    preset.checkpoint,
                    revision=preset.revision,
                    allow_patterns=[
                        "model*.safetensors",
                        "model.safetensors.index.json",
                    ],
                )
            )
        load_weights(model, directory, device)
    return model.requires_grad_(False)
