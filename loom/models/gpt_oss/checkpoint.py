"""Load pinned GPT-OSS checkpoints with packed or BF16 expert weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType
from loom.parallelism import owned_expert_range

from ..base import ModelPreset
from .experts import make_experts

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import GptOss


@dataclass(frozen=True)
class GptOssPreset(ModelPreset):
    num_hidden_layers: int
    num_local_experts: int

    supports_full_finetuning = True
    has_experts = True

    @property
    def tokenizer_source(self) -> tuple[str, str]:
        # Both sizes share the same Harmony vocabulary and chat template.
        base = PRESETS["gpt-oss-20b"]
        return base.checkpoint, base.revision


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


def load_packed_snapshot(
    directory: str | Path,
    device: torch.device | str,
    *,
    expert_range: tuple[int, int] | None = None,
) -> GptOss:
    """Stream released tensors into a meta-initialized decoder, preserving the raw expert bytes."""
    from safetensors import safe_open
    from transformers import GptOssConfig

    from .model import GptOss

    directory = Path(directory)
    config = GptOssConfig.from_pretrained(directory, local_files_only=True)
    config.use_cache = False
    model = GptOss(config, device="meta", dtype=torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.experts = make_experts(
            config, packed=True, device="meta", expert_range=expert_range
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
    train_base: bool,
    parallelism: Parallelism | None = None,
    directory: str | Path | None = None,
) -> GptOss:
    if dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    if directory is None:
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            preset.checkpoint,
            revision=preset.revision,
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
    owned = owned_expert_range(preset.num_local_experts, parallelism)
    model = load_packed_snapshot(directory, device, expert_range=owned)
    if train_base:
        _dequantize_experts(model)
    return model


def _dequantize_experts(model: GptOss) -> None:
    """Decode one bank at a time, keeping the released [expert, out, in] order."""
    from loom.kernels.moe.weights.mxfp4_decode import decode_weight

    for layer in model.decoder_layers():
        packed = layer.mlp.experts
        assert packed.weight_format == DType.MXFP4
        dense = make_experts(
            model.backbone.config, expert_range=packed.expert_range, device="meta"
        )
        assert isinstance(packed.gate_up_proj, BlockScaledTensor)
        assert isinstance(packed.down_proj, BlockScaledTensor)
        assert (
            packed.gate_up_proj_bias is not None and packed.down_proj_bias is not None
        )
        dense.gate_up_proj = nn.Parameter(decode_weight(*packed.gate_up_proj.parts))
        dense.down_proj = nn.Parameter(decode_weight(*packed.down_proj.parts))
        dense.gate_up_proj_bias = nn.Parameter(packed.gate_up_proj_bias)
        dense.down_proj_bias = nn.Parameter(packed.down_proj_bias)
        layer.mlp.experts = dense
