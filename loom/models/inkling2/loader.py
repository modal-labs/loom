"""Build Inkling 2 from the mixed-precision text checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from .. import snapshot
from ..base import BuildOptions
from ..moe import ExpertBank
from .checkpoint import PRESETS
from .model import Inkling2

if TYPE_CHECKING:
    from safetensors import safe_open

    from loom.parallelism import Parallelism


def checkpoint_weight(
    format: str | DType,
    values: Tensor,
    block_scales: Tensor,
    *,
    amax: Tensor | None = None,
    outer_scale_denominator: Tensor | None = None,
) -> BlockScaledTensor:
    """Use the release's _weight, _weight_scale and optional NVFP4 sidecars."""
    fmt = DType(format)
    if values.ndim != 3 or not values.numel():
        raise ValueError("Inkling expects a nonempty [expert, output, input] bank")
    if fmt == DType.NVFP4:
        if (
            amax is None
            or outer_scale_denominator is None
            or amax.shape != (values.size(0),)
            or outer_scale_denominator.shape != (1,)
            or amax.dtype != torch.float32
            or outer_scale_denominator.dtype != torch.float32
            or amax.device != values.device
            or outer_scale_denominator.device != values.device
        ):
            raise ValueError(
                "nvfp4 requires checkpoint FP32 expert amax and tensor denominator"
            )
        if not (
            torch.isfinite(outer_scale_denominator) & (outer_scale_denominator > 0)
        ).all():
            raise ValueError("nvfp4 denominator must be finite and positive")
        if not (torch.isfinite(amax) & (amax >= 0)).all():
            raise ValueError("nvfp4 amax must be finite and nonnegative")
        return BlockScaledTensor(
            values, block_scales, amax / outer_scale_denominator, format=fmt
        )
    if fmt != DType.MXFP8:
        raise ValueError("Inkling expert format must be nvfp4 or mxfp8")
    if amax is not None or outer_scale_denominator is not None:
        raise ValueError("mxfp8 has no amax or outer-scale denominator")
    bank = BlockScaledTensor(values, block_scales, format=fmt)
    if bank.block_shape != (1, 32):
        raise ValueError("Inkling expects a rowwise MXFP8 scale per 32 columns")
    return bank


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
        return checkpoint_weight(
            target.format,
            rows(key),
            rows(f"{key}_scale"),
            amax=rows(f"{key}_amax") if nvfp4 else None,
            outer_scale_denominator=reader.get_tensor(f"{key}_outer_scale_denominator")
            if nvfp4
            else None,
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
