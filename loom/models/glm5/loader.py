"""Stream local text parameters, keeping GLM-5.4 routed experts in MXFP8."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.layers.linear import FP8BlockLinear, Linear
from loom.numerics import DType
from loom.parallelism import owned_expert_range

from ..moe import ExpertBank
from ..snapshot import prepare_snapshot
from .checkpoint import Glm5Preset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Glm5


def _destinations(model: Glm5) -> dict[str, Tensor]:
    weights: dict[str, Tensor] = {}
    for path, module in model.named_modules():
        if isinstance(module, ExpertBank):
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
                key = f"{path}.{name}"
                if isinstance(param, BlockScaledTensor):
                    weights[key] = param.blocks
                    weights[key + "_scale_inv"] = param.scales
                else:
                    weights[key] = param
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


def _pack_linears(model: torch.nn.Module, index: Collection[str]) -> None:
    for path, layer in tuple(model.named_modules()):
        if not isinstance(layer, Linear) or f"{path}.weight_scale_inv" not in index:
            continue
        if path.endswith((".self_attn.kv_b_proj", ".indexer.wk")):
            continue
        n, k = layer.weight.shape
        if layer.bias is not None or n % 32 or k % 32:
            raise ValueError(f"Unsupported MXFP8 projection {path}")
        packed = BlockScaledTensor(
            torch.empty((n, k), device=layer.weight.device, dtype=torch.float8_e4m3fn),
            torch.empty((n, k // 32), device=layer.weight.device, dtype=torch.uint8),
            format=DType.MXFP8,
        )
        model.set_submodule(path, FP8BlockLinear(packed))


@torch.no_grad()
def load_weights(model: Glm5, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if model.config.native_mxfp8:
        _pack_linears(model, index)
    model.to_empty(device=device)
    shards: dict[str, dict[str, Tensor]] = defaultdict(dict)
    for name, dest in _destinations(model).items():
        if name not in index:
            raise ValueError(f"Missing GLM tensor {name}")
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
                    if model.config.native_mxfp8:
                        if name.endswith("_scale_inv") and src.amax() == 255:
                            raise ValueError(f"Nonfinite MXFP8 scale {name}")
                        if src.dtype == torch.bfloat16 and name + "_scale_inv" in index:
                            raise ValueError(f"Expected MXFP8 weights for {name}")
                    dest.copy_(src)
                elif src.dtype == torch.float8_e4m3fn and dest.dtype == torch.bfloat16:
                    scale_name = name + "_scale_inv"
                    if model.config.native_mxfp8 and index.get(scale_name) != shard:
                        raise ValueError(f"Expected {scale_name} in {shard}")
                    scale = reader.get_tensor(scale_name)
                    if model.config.native_mxfp8 and (
                        scale.dtype != torch.uint8
                        or not scale.numel()
                        or scale.amax() == 255
                        or scale.shape != (src.size(0), src.size(1) // 32)
                    ):
                        raise ValueError(f"Invalid MXFP8 scale {scale_name}")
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
) -> Glm5:
    from .model import Glm5

    if dtype != torch.bfloat16:
        raise ValueError("GLM-5 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("GLM-5 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("GLM-5 requires Blackwell for sparse attention indexing")
    c = preset.config()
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
