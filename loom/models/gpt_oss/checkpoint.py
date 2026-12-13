"""Load the pinned GPT-OSS checkpoint with packed or BF16 expert weights."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

CHECKPOINT_ID = "openai/gpt-oss-20b"
CHECKPOINT_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"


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
    device: str | torch.device,
    dtype: torch.dtype,
    *,
    expert_weights: str | None = "bf16",
    expert_range: tuple[int, int] | None = None,
) -> torch.nn.Module:
    if dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    if expert_weights == "mxfp4":
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            CHECKPOINT_ID,
            revision=CHECKPOINT_REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
        return load_packed_snapshot(directory, device, expert_range=expert_range)
    if expert_weights not in (None, "bf16"):
        raise ValueError("GPT-OSS expert weights must be mxfp4 or bf16")

    from transformers import AutoModelForCausalLM
    from transformers.utils.quantization_config import Mxfp4Config

    return AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_ID,
        revision=CHECKPOINT_REVISION,
        use_safetensors=True,
        quantization_config=Mxfp4Config(dequantize=True),
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="eager",
        use_cache=False,
    )
