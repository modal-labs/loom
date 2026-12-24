"""Preset snapshot selection and loading for standard safetensors checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from loom.layers.linear import Linear

if TYPE_CHECKING:
    from .base import Model, ModelPreset
    from .gpt_oss.model import GptOss
    from .qwen3.model import Qwen3


def prepare_snapshot(
    model: Model,
    preset: ModelPreset,
    device: torch.device,
    directory: Path | None,
    *,
    extra_files: tuple[str, ...] = (),
) -> Path | None:
    """Record the base checkpoint and locate its files unless building on meta."""
    if directory is not None:
        model.base_model_name_or_path = str(directory)
        return None if device.type == "meta" else directory

    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type == "meta":
        return None

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            preset.checkpoint,
            revision=preset.revision,
            allow_patterns=[
                "model*.safetensors",
                "model.safetensors.index.json",
                *extra_files,
            ],
        )
    )


def initialize_decoder(model: Qwen3 | GptOss, dtype: torch.dtype) -> None:
    config = model.backbone.config
    if config.attention_dropout:
        raise ValueError("Loom attention requires zero dropout")
    model.pad_token_id = config.pad_token_id or 0
    model.vocab_size = config.vocab_size
    model.max_seq_len = config.max_position_embeddings
    model.lm_head = Linear(
        config.hidden_size, config.vocab_size, bias=False, dtype=dtype
    )
    for module in model.modules():
        if isinstance(module, (Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=config.initializer_range)
            if isinstance(module, Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])

    model.tie_weights()


def tie_decoder_weights(model: Qwen3 | GptOss) -> None:
    if model.backbone.config.tie_word_embeddings:
        model.lm_head.weight = model.backbone.embed_tokens.weight


def load_decoder_weights(
    model: Qwen3 | GptOss,
    checkpoint: str | Path,
    device: torch.device,
    *,
    revision: str | None = None,
    strict_dtype: bool = False,
) -> None:
    """Materialize a meta decoder from a local or pinned Hub checkpoint."""
    if revision is not None:
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download(
            str(checkpoint),
            revision=revision,
            allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
        )
    directory = Path(checkpoint)
    from safetensors import safe_open

    index = directory / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
    files = set(shards.values()) if shards is not None else {"model.safetensors"}
    schema = model.state_dict()
    state = {}
    tied = model.backbone.config.tie_word_embeddings
    for shard in sorted(files):
        if Path(shard).name != shard:
            raise ValueError(f"Invalid {type(model).__name__} shard name: {shard}")
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key not in schema or (
                    shards is not None and shards.get(key) != shard
                ):
                    raise ValueError(
                        f"Unexpected {type(model).__name__} tensor {key} in {shard}"
                    )
                value = model.convert_hf_weight(key, reader.get_tensor(key))
                expected = schema[key]
                # Official releases use BF16 scales. Loom stores them in FP32.
                if key.endswith(".weight_scale_inv") and value.dtype == torch.bfloat16:
                    value = value.float()
                if not strict_dtype and value.is_floating_point():
                    value = value.to(expected.dtype)
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    raise ValueError(
                        f"Invalid {type(model).__name__} tensor {key}: {value.dtype} {value.shape}, "
                        f"expected {expected.dtype} {expected.shape}"
                    )
                if tied and key == "lm_head.weight":
                    continue
                state[key] = value.to(device).contiguous()
    # The Qwen3 4B release includes both keys. Local HF saves may omit the tied head.
    if tied and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    if missing := schema.keys() - state.keys():
        raise ValueError(
            f"Missing {type(model).__name__} checkpoint tensors: {sorted(missing)}"
        )
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model.to(device)
