"""Load pinned GPT-OSS checkpoints with packed or BF16 expert weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from loom.parallelism import Parallelism


@dataclass(frozen=True)
class GptOssPreset:
    checkpoint: str
    revision: str
    num_hidden_layers: int
    num_local_experts: int


PRESETS = {
    "gpt-oss-20b": GptOssPreset(
        checkpoint="openai/gpt-oss-20b",
        revision="6cee5e81ee83917806bbde320786a8fb61efebee",
        num_hidden_layers=24,
        num_local_experts=32,
    ),
    "gpt-oss-120b": GptOssPreset(
        checkpoint="openai/gpt-oss-120b",
        revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        num_hidden_layers=36,
        num_local_experts=128,
    ),
}


def owned_expert_range(
    total: int, parallelism: Parallelism | None
) -> tuple[int, int] | None:
    """Select the checkpoint rows owned by this rank before loading packed weights."""
    from torch import distributed as dist

    if parallelism is None or parallelism.ep == 1:
        return None
    local, remainder = divmod(total, parallelism.ep)
    if remainder:
        raise ValueError(
            f"{total} GPT-OSS experts cannot be evenly sharded over EP{parallelism.ep}"
        )
    if not dist.is_initialized():
        return None
    parallelism.validate_runtime(dist.get_world_size())
    start = (dist.get_rank() % parallelism.ep) * local
    return start, start + local


def load_packed_snapshot(
    directory: str | Path,
    device: torch.device | str,
    *,
    expert_range: tuple[int, int] | None = None,
) -> nn.Module:
    """Stream released tensors into a meta-initialized decoder, preserving the raw expert bytes."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    from .packed import PackedExperts

    directory = Path(directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    config.use_cache = False
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        )
    for layer in model.model.layers:
        layer.mlp.experts = PackedExperts(
            config, device="meta", expert_range=expert_range
        )
    schema = model.state_dict()
    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if set(index) != set(schema):
        raise ValueError(
            f"Packed checkpoint key mismatch: missing={set(schema) - set(index)}, extra={set(index) - set(schema)}"
        )
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if index.get(name) != shard:
                    raise ValueError(f"Unexpected tensor {name} in shard {shard}")
                target = schema[name]
                stored = reader.get_slice(name)
                owned = expert_range is not None and ".mlp.experts." in name
                expected = (
                    (config.num_local_experts, *target.shape[1:])
                    if owned
                    else target.shape
                )
                if tuple(stored.get_shape()) != tuple(expected):
                    raise ValueError(
                        f"Invalid packed checkpoint tensor {name}: {stored.get_shape()}"
                    )
                value = (
                    stored[slice(*expert_range)] if owned else reader.get_tensor(name)
                )
                if target.dtype == torch.uint8 and value.dtype != torch.uint8:
                    raise ValueError(
                        f"Invalid packed checkpoint tensor {name}: {value.dtype}"
                    )
                state[name] = value.to(device=device, dtype=target.dtype)
    model.load_state_dict(state, assign=True, strict=True)
    # Nonpersistent rotary frequencies were initialized on CPU, outside the meta parameters.
    return model.to(device)


def load_pretrained(
    preset: GptOssPreset,
    device: str | torch.device,
    dtype: torch.dtype,
    *,
    expert_weights: str | None = "bf16",
    parallelism: Parallelism | None = None,
) -> torch.nn.Module:
    if dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    if expert_weights == "mxfp4":
        from huggingface_hub import snapshot_download

        owned = owned_expert_range(preset.num_local_experts, parallelism)
        directory = snapshot_download(
            preset.checkpoint,
            revision=preset.revision,
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
        return load_packed_snapshot(directory, device, expert_range=owned)
    if expert_weights not in (None, "bf16"):
        raise ValueError("GPT-OSS expert weights must be mxfp4 or bf16")

    from transformers import AutoModelForCausalLM
    from transformers.utils.quantization_config import Mxfp4Config

    return AutoModelForCausalLM.from_pretrained(
        preset.checkpoint,
        revision=preset.revision,
        use_safetensors=True,
        quantization_config=Mxfp4Config(dequantize=True),
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="eager",
        use_cache=False,
    )
