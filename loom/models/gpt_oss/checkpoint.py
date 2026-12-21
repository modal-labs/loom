"""Load pinned GPT-OSS checkpoints with packed or BF16 expert weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loom.numerics import DType
from loom.parallelism import owned_expert_range
from loom.presets import ModelPreset

if TYPE_CHECKING:
    import torch

    from loom.parallelism import Parallelism

    from .model import GptOss


@dataclass(frozen=True)
class GptOssPreset(ModelPreset):
    num_hidden_layers: int
    num_local_experts: int

    supports_full_finetuning = True
    max_context_length = 131072
    lora_expert_weights = DType.MXFP4

    @property
    def num_experts(self) -> int:
        return self.num_local_experts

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
    import torch
    from safetensors import safe_open
    from transformers import GptOssConfig

    from .model import GptOss
    from .packed import PackedExperts

    directory = Path(directory)
    config = GptOssConfig.from_pretrained(directory, local_files_only=True)
    config.use_cache = False
    model = GptOss(config, device="meta", dtype=torch.bfloat16)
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
    directory: str | Path | None = None,
) -> GptOss:
    import torch

    if dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    if expert_weights not in (None, "bf16", "mxfp4"):
        raise ValueError("GPT-OSS expert weights must be mxfp4 or bf16")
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
    if expert_weights == "mxfp4":
        owned = owned_expert_range(preset.num_local_experts, parallelism)
        return load_packed_snapshot(directory, device, expert_range=owned)
    model = load_packed_snapshot(directory, device)
    _dequantize_experts(model)
    return model


def _dequantize_experts(model: GptOss) -> None:
    """Decode one bank at a time, keeping the released [expert, out, in] order."""
    import torch
    from torch import nn

    from loom.kernels.moe.weights.mxfp4_decode import decode_weight

    from .experts import DenseExperts
    from .packed import PackedExperts

    for layer in model.decoder_layers():
        packed = layer.mlp.experts
        assert isinstance(packed, PackedExperts)
        with torch.device("meta"):
            dense = DenseExperts(model.backbone.config, torch.bfloat16)
        for name in ("gate_up_proj", "down_proj"):
            value = decode_weight(*getattr(packed, name).parts)
            setattr(dense, name, nn.Parameter(value))
            setattr(
                dense, name + "_bias", nn.Parameter(getattr(packed, name + "_bias"))
            )
        layer.mlp.experts = dense
