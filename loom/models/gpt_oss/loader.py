"""Build GPT-OSS from released MXFP4 weights, decoding experts for full tuning."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from transformers import GptOssConfig

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from ..base import BuildOptions
from ..snapshot import WeightIndex, download_snapshot
from .checkpoint import PRESETS, GptOssPreset
from .experts import make_experts
from .model import GptOss

if TYPE_CHECKING:
    from safetensors import safe_open

    from loom.parallelism import Parallelism


def load_packed_snapshot(
    directory: str | Path,
    device: torch.device | str,
    *,
    expert_range: tuple[int, int] | None = None,
) -> GptOss:
    """Stream released tensors into a meta-initialized decoder, preserving the raw expert bytes."""
    directory = Path(directory)
    config = GptOssConfig.from_pretrained(directory, local_files_only=True)
    config.use_cache = False
    model = GptOss(config, device="meta", dtype=torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.experts = make_experts(
            config, packed=True, device="meta", expert_range=expert_range
        )

    def read(reader: safe_open, key: str, target: Tensor) -> Tensor:
        if expert_range is not None and ".mlp.experts." in key:
            stored = reader.get_slice(key)
            if tuple(stored.get_shape()) != (
                config.num_local_experts,
                *target.shape[1:],
            ):
                raise ValueError(
                    f"Invalid packed checkpoint tensor {key}: {stored.get_shape()}"
                )
            value = stored[slice(*expert_range)]
        else:
            value = reader.get_tensor(key)
        # Packed components must already be bytes. Dense tensors can be cast.
        return value if target.dtype == torch.uint8 else value.to(target.dtype)

    WeightIndex(directory).assign(model, device, read=read)
    return model


def load_pretrained(preset: GptOssPreset, options: BuildOptions) -> GptOss:
    if options.dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    directory = options.directory or download_snapshot(
        preset.checkpoint,
        preset.revision,
        weight_pattern="model-*.safetensors",
        extra_files=("config.json",),
    )
    owned = options.expert_range(preset.num_local_experts)
    model = load_packed_snapshot(directory, options.device, expert_range=owned)
    if options.full_finetuning:
        _dequantize_experts(model)
    if options.directory is None:
        model.base_model_name_or_path = preset.checkpoint
        model.base_model_revision = preset.revision
    else:
        model.base_model_name_or_path = str(options.directory)
    return model


def _dequantize_experts(model: GptOss) -> None:
    """Decode one bank at a time, keeping the released [expert, out, in] order."""
    from loom.kernels.moe.weights.packed import PackedWeight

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
        dense.gate_up_proj = nn.Parameter(
            PackedWeight(DType.MXFP4, *packed.gate_up_proj.parts).dequantize()
        )
        dense.down_proj = nn.Parameter(
            PackedWeight(DType.MXFP4, *packed.down_proj.parts).dequantize()
        )
        dense.gate_up_proj_bias = nn.Parameter(packed.gate_up_proj_bias)
        dense.down_proj_bias = nn.Parameter(packed.down_proj_bias)
        layer.mlp.experts = dense


def build_gpt_oss(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
    *,
    train_base: bool = True,
    parallelism: Parallelism | None = None,
    directory: Path | None = None,
) -> GptOss:
    return PRESETS[name].build(
        BuildOptions(
            device=torch.device(device),
            dtype=dtype,
            weights=weights,
            parallelism=parallelism,
            directory=directory,
            full_finetuning=train_base,
        )
    )
