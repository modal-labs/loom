"""Load only the local text tensors from the unconverted DeepSeek release."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.host_memory import host_writer
from loom.numerics import DType

from .. import snapshot
from ..blockscaled import mxfp4_checkpoint_parts
from .engram import Engram

if TYPE_CHECKING:
    from safetensors import safe_open

    from .model import DeepseekV41


def _dense(weight: Tensor, scale: Tensor) -> Tensor:
    """FP8 projections use one unsigned power-of-two scale per 32x32 tile."""
    m, n = weight.shape
    if (
        weight.dtype != torch.float8_e4m3fn
        or scale.dtype != torch.float8_e8m0fnu
        or scale.shape != (m // 32, n // 32)
    ):
        raise ValueError("Expected 32x32 E4M3 weights and E8M0 scales")
    return BlockScaledTensor(
        weight, scale.view(torch.uint8), format=DType.MXFP8
    ).dequantize()


@torch.no_grad()
def load_weights(model: DeepseekV41, directory: Path, device: torch.device) -> None:
    index = snapshot.WeightIndex(directory)
    parts = {}
    for i, block in enumerate(model.decoder_layers()):
        bank = block.ffn.experts
        bank.to_empty(device=device)
        parts.update(
            mxfp4_checkpoint_parts(bank, f"layers.{i}.ffn.experts", "weight", "scale")
        )
        if isinstance(block.engram, Engram):
            block.engram.prepare_host(directory, device)

    dense = {}
    for name, param in snapshot.dense_parameters(model).items():
        if name in model.host_parameter_names:
            if host_writer(param):
                parts[name] = param
        else:
            key = "head.weight" if name == "lm_head.weight" else name
            dense[key] = snapshot.ParameterTarget(model, name, device)

    def read(reader: safe_open, key: str, dest: Tensor) -> Tensor:
        value = reader.get_tensor(key)
        if dest.dtype == torch.uint8:
            expected = torch.int8 if key.endswith(".weight") else torch.float8_e8m0fnu
            if value.dtype != expected:
                raise ValueError(f"Expected {expected} for {key}")
            return value.view(torch.uint8)
        if key in dense and value.dtype == torch.float8_e4m3fn:
            scale = reader.get_tensor(key.removesuffix(".weight") + ".scale")
            return _dense(value.to(device), scale.to(device))
        return value

    index.load(dense | parts, read=read)
    if dist.is_initialized():
        dist.barrier()
