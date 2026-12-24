"""Stream the NVIDIA Kimi K2.6 text decoder and rank-local ModelOpt experts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor

from .. import snapshot
from ..moe import ExpertBank

if TYPE_CHECKING:
    from safetensors import safe_open

    from .model import KimiK2


@torch.no_grad()
def load_weights(model: KimiK2, directory: Path, device: torch.device) -> None:
    index = snapshot.WeightIndex(directory)
    model.to_empty(device=device)
    parts = {
        "language_model." + name: p
        for name, p in snapshot.dense_parameters(model).items()
    }

    # A single expert's projections can span shards. Collect the per-matrix
    # multipliers on CPU to check the shared gate/up scale before uploading it.
    scales: list[tuple[Tensor, Tensor, Tensor]] = []
    for path, bank in model.named_modules():
        if not isinstance(bank, ExpertBank):
            continue
        gate_up, down = bank.gate_up_proj, bank.down_proj
        assert isinstance(gate_up, BlockScaledTensor)
        assert isinstance(down, BlockScaledTensor)
        assert gate_up.expert_scales is not None and down.expert_scales is not None
        outer = torch.empty(3, bank.num_experts, dtype=torch.float32, device="cpu")
        scales.append((outer, gate_up.expert_scales, down.expert_scales))
        # Loom scales activations dynamically, so input_scale is unused.
        for name, weight, rows, scale in (
            ("gate_proj", gate_up, slice(0, None, 2), outer[0]),
            ("up_proj", gate_up, slice(1, None, 2), outer[1]),
            ("down_proj", down, slice(None), outer[2]),
        ):
            for local, expert in enumerate(range(*bank.expert_range)):
                prefix = f"language_model.{path}.{expert}.{name}."
                parts[prefix + "weight"] = weight.blocks[local, rows]
                parts[prefix + "weight_scale"] = weight.scales[local, rows]
                parts[prefix + "weight_scale_2"] = scale[local]

    def read(reader: safe_open, key: str, dest: Tensor) -> Tensor:
        value = reader.get_tensor(key)
        if key.endswith(".e_score_correction_bias"):
            if value.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 for {key}")
            return value.to(dest.dtype)
        return value

    index.load(parts, read=read, non_blocking=True)
    for outer, gate_up_scale, down_scale in scales:
        if not torch.equal(outer[0], outer[1]):
            raise ValueError("NVFP4 gate and up must share weight_scale_2 per expert")
        gate_up_scale.copy_(outer[0], non_blocking=True)
        down_scale.copy_(outer[2], non_blocking=True)
