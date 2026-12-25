"""Build Inkling 2 from the mixed-precision text checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.numerics import DType

from .. import snapshot
from ..base import BuildOptions
from ..moe import ExpertBank
from .checkpoint import PRESETS
from .model import Inkling2

if TYPE_CHECKING:
    from safetensors import safe_open

    from loom.parallelism import Parallelism


def load_weights(model: nn.Module, directory: Path, device: torch.device) -> None:
    """Read local expert rows with their scales. W13 and W2 may be in different files."""

    model.to_empty(device=device)

    def read(reader: safe_open, key: str, target: Tensor) -> Tensor:
        if not isinstance(target, BlockScaledTensor):
            return reader.get_tensor(key)
        bank = model.get_submodule(key.rpartition(".")[0])
        assert isinstance(bank, ExpertBank)
        if bank.moe_plan is not None:
            raise RuntimeError(
                "load frozen experts before preparing their GEMM operands"
            )

        def rows(name: str) -> Tensor:
            stored = reader.get_slice(name)
            if stored.get_shape()[0] != bank.total_experts:
                raise ValueError(f"unexpected expert count for {name}")
            return stored[slice(*bank.expert_range)]

        nvfp4 = target.format == DType.NVFP4
        packed = InklingPackedWeight.from_checkpoint(
            target.format,
            rows(key),
            rows(f"{key}_scale"),
            amax=rows(f"{key}_amax") if nvfp4 else None,
            outer_scale_denominator=reader.get_tensor(f"{key}_outer_scale_denominator")
            if nvfp4
            else None,
        )
        return BlockScaledTensor(
            packed.values,
            packed.block_scales,
            packed.expert_scales,
            format=target.format,
        )

    weights = snapshot.dense_parameters(model)
    for path, bank in model.named_modules():
        if isinstance(bank, ExpertBank):
            weights[f"{path}.w13_weight"] = bank.gate_up_proj
            weights[f"{path}.w2_weight"] = bank.down_proj
    snapshot.WeightIndex(directory).load(weights, read=read)


def build_inkling2(
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    *,
    parallelism: Parallelism | None = None,
    directory: Path | None = None,
) -> Inkling2:
    return PRESETS[name].build(
        BuildOptions(
            device=device,
            dtype=dtype,
            weights=weights,
            parallelism=parallelism,
            directory=directory,
        )
    )
