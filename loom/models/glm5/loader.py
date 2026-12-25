"""Stream local text parameters into dense or packed checkpoint weights."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.blockscaled import convert
from loom.numerics import DType

from .. import snapshot
from ..moe import ExpertBank

if TYPE_CHECKING:
    from safetensors import safe_open

    from .model import Glm5


def _destinations(model: Glm5) -> dict[str, Tensor]:
    weights: dict[str, Tensor] = {}

    def add(key: str, weight: Tensor, *index: int | slice) -> None:
        if isinstance(weight, BlockScaledTensor):
            weights[key] = weight.blocks[index]
            weights[key + "_scale_inv"] = weight.scales[index]
        else:
            weights[key] = weight[index]

    for path, module in model.named_modules():
        if not isinstance(module, ExpertBank):
            for name, param in module.named_parameters(recurse=False):
                add(f"{path}.{name}", param)
            continue
        # Block FP8 stores independent scale grids for gate and up.
        if module.weight_format == DType.FP8_BLOCK:
            projections = tuple(
                (name, weight, slice(None))
                for name, weight in module.named_parameters(recurse=False)
            )
        else:
            projections = (
                ("gate_proj", module.gate_up_proj, slice(0, None, 2)),
                ("up_proj", module.gate_up_proj, slice(1, None, 2)),
                ("down_proj", module.down_proj, slice(None)),
            )
        for local, expert in enumerate(range(*module.expert_range)):
            for name, weight, rows in projections:
                add(f"{path}.{expert}.{name}.weight", weight, local, rows)
    return weights


def _decode_fp8(src: Tensor, scale: Tensor, dest: Tensor) -> None:
    if dest.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 destination for GLM FP8 weights")
    rows, cols = src.shape
    if scale.dtype == torch.uint8:
        # GLM-5.4 stores raw UE8M0 exponents for groups of 32 input channels.
        if cols % 32 or scale.shape != (rows, cols // 32):
            raise ValueError("Expected one MXFP8 weight_scale_inv per 1x32 block")
        fmt = DType.MXFP8
    elif scale.dtype == torch.float32 and rows % 128 == cols % 128 == 0:
        fmt = DType.FP8_BLOCK
    else:
        # The rotary tail may occupy a partial tile. Some releases use E8M0 scales.
        from loom.kernels.moe.weights.fp8_block import FP8BlockWeight

        packed = FP8BlockWeight(src.unsqueeze(0), scale.unsqueeze(0))
        convert(packed, dest.unsqueeze(0))
        return
    convert(BlockScaledTensor(src, scale, format=fmt), dest)


@torch.no_grad()
def load_weights(model: Glm5, directory: Path, device: torch.device) -> None:
    index = snapshot.WeightIndex(directory)
    model.to_empty(device=device)

    def tensor(reader: safe_open, key: str) -> Tensor:
        value = reader.get_tensor(key)
        # UE8M0 reserves byte 255 for NaN. Check on CPU before the device copy.
        if (
            value.dtype == torch.uint8
            and key.endswith("_scale_inv")
            and value.amax() == 255
        ):
            raise ValueError(f"Nonfinite MXFP8 scale {key}")
        return value

    def read(reader: safe_open, key: str, dest: Tensor) -> Tensor:
        src = tensor(reader, key)
        if src.dtype == torch.float8_e4m3fn and dest.dtype == torch.bfloat16:
            if src.shape != dest.shape:
                raise ValueError(f"Invalid GLM tensor shape for {key}")
            scale = tensor(reader, key + "_scale_inv")
            _decode_fp8(src.to(device), scale.to(device), dest)
            return dest
        return src

    index.load(_destinations(model), read=read)
