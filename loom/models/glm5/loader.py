"""Stream local text parameters, keeping frozen routed experts in checkpoint precision."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.parallelism import owned_expert_range

from ..moe import ExpertBank
from ..snapshot import prepare_snapshot
from .checkpoint import Glm5Preset
from .packed import FP8BlockExpertBank

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Glm5


def _destinations(model: Glm5) -> dict[str, Tensor]:
    weights: dict[str, Tensor] = {}
    for path, module in model.named_modules():
        if isinstance(module, FP8BlockExpertBank):
            for name, weight in module.named_parameters(recurse=False):
                assert isinstance(weight, BlockScaledTensor)
                for local, expert in enumerate(range(*module.expert_range)):
                    key = f"{path}.{expert}.{name}.weight"
                    weights[key] = weight.blocks[local]
                    weights[key + "_scale_inv"] = weight.scales[local]
        elif isinstance(module, ExpertBank):
            for local, expert in enumerate(range(*module.expert_range)):
                for name, weight, rows in (
                    ("gate_proj", module.gate_up_proj, slice(0, None, 2)),
                    ("up_proj", module.gate_up_proj, slice(1, None, 2)),
                    ("down_proj", module.down_proj, slice(None)),
                ):
                    key = f"{path}.{expert}.{name}.weight"
                    if isinstance(weight, BlockScaledTensor):
                        weights[key] = weight.blocks[local, rows]
                        weights[key + "_scale_inv"] = weight.scales[local, rows]
                    else:
                        weights[key] = weight[local, rows]
        else:
            for name, param in module.named_parameters(recurse=False):
                weights[f"{path}.{name}"] = param
    return weights


def _decode_fp8(src: Tensor, scale: Tensor, dest: Tensor) -> None:
    if dest.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 destination for GLM FP8 weights")
    if scale.dtype == torch.uint8:
        # GLM-5.4 stores raw UE8M0 exponents for groups of 32 input channels.
        rows, cols = src.shape
        if cols % 32 or scale.shape != (rows, cols // 32):
            raise ValueError("Expected one MXFP8 weight_scale_inv per 1x32 block")
        values = src.view(rows, -1, 32).float()
        scales = scale.view(torch.float8_e8m0fnu).float()
        torch.mul(values, scales.unsqueeze(-1), out=dest.view_as(values))
    else:
        from loom.kernels.moe.weights.fp8_block import FP8BlockWeight

        packed = FP8BlockWeight(src.unsqueeze(0), scale.unsqueeze(0))
        packed._decode_into(dest.unsqueeze(0))


@torch.no_grad()
def load_weights(model: Glm5, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    model.to_empty(device=device)
    shards: dict[str, dict[str, Tensor]] = defaultdict(dict)
    for name, dest in _destinations(model).items():
        shard = index[name]
        if not shard or Path(shard).name != shard:
            raise ValueError(f"Invalid GLM checkpoint shard {shard!r}")
        shards[shard][name] = dest
    for shard, parts in shards.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            for name, dest in parts.items():
                src = reader.get_tensor(name)
                if src.shape != dest.shape:
                    raise ValueError(f"Invalid GLM tensor shape for {name}")
                if src.dtype == dest.dtype:
                    dest.copy_(src)
                elif src.dtype == torch.float8_e4m3fn and dest.dtype == torch.bfloat16:
                    scale = reader.get_tensor(name + "_scale_inv")
                    _decode_fp8(src.to(device), scale.to(device), dest)
                else:
                    raise ValueError(
                        f"Invalid GLM tensor dtype for {name}: {src.dtype}"
                    )


def build_glm5(
    preset: Glm5Preset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
    directory: Path | None = None,
    *,
    full_finetuning: bool = False,
) -> Glm5:
    from .model import Glm5

    if dtype != torch.bfloat16:
        raise ValueError("GLM-5 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("GLM-5 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("GLM-5 requires Blackwell for sparse attention indexing")
    c = preset.config(full_finetuning=full_finetuning)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Glm5(c, owned_expert_range(c.n_routed_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    if snapshot := prepare_snapshot(model, preset, device, directory):
        load_weights(model, snapshot, device)
    return model.requires_grad_(False)
