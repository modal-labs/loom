"""Stream local GLM text parameters, retaining routed MXFP8 weights in place."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.layers.linear import FP8BlockLinear, Linear
from loom.numerics import DType
from loom.parallelism import owned_expert_range

from ..moe import ExpertBank
from ..snapshot import prepare_snapshot
from .checkpoint import Glm5Preset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Glm5


_BF16_PROJECTIONS = (".self_attn.kv_b_proj", ".indexer.wk")


def _destinations(model: Glm5) -> dict[str, Tensor]:
    weights: dict[str, Tensor] = {}
    for path, module in model.named_modules():
        if isinstance(module, ExpertBank):
            for local, expert in enumerate(range(*module.expert_range)):
                prefix = f"{path}.{expert}."
                weights[prefix + "gate_proj.weight"] = module.gate_up_proj[local, ::2]
                weights[prefix + "up_proj.weight"] = module.gate_up_proj[local, 1::2]
                weights[prefix + "down_proj.weight"] = module.down_proj[local]
        else:
            if path.startswith("model.language_model.loop_damp_gates."):
                path = "loop_region_gate_1_" + path.rsplit(".", 1)[-1]
            for name, param in module.named_parameters(recurse=False):
                weights[f"{path}.{name}"] = param
    return weights


def _load_mxfp8(name: str, dest: Tensor, src: Tensor, scale: Tensor) -> None:
    if (
        src.ndim != 2
        or src.size(1) % 32
        or scale.dtype != torch.uint8
        or scale.shape != (src.size(0), src.size(1) // 32)
        or scale.amax() == 255
    ):
        raise ValueError(f"Expected finite uint8 E8M0 scales per 1x32 block for {name}")
    if isinstance(dest, BlockScaledTensor):
        dest.blocks.copy_(src)
        dest.scales.copy_(scale)
        return
    packed = InklingPackedWeight(
        DType.MXFP8,
        src.to(dest.device).unsqueeze(0),
        scale.to(dest.device).unsqueeze(0),
    )
    if dest.is_cuda:
        from loom.kernels.moe.weights.inkling_dequant_cuda import decode_into

        decode_into(packed, dest.unsqueeze(0))
    else:
        dest.copy_(packed.dequantize()[0])


@torch.no_grad()
def load_weights(model: Glm5, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if model.config.loop:
        for path, layer in tuple(model.named_modules()):
            if not isinstance(layer, Linear) or f"{path}.weight_scale_inv" not in index:
                continue
            if path.endswith(_BF16_PROJECTIONS):
                continue
            n, k = layer.weight.shape
            if layer.bias is not None or n % 32 or k % 32:
                raise ValueError(f"Unsupported MXFP8 projection {path}")
            packed = BlockScaledTensor(
                torch.empty((n, k), device="meta", dtype=torch.float8_e4m3fn),
                torch.empty((n, k // 32), device="meta", dtype=torch.uint8),
                format=DType.MXFP8,
            )
            model.set_submodule(path, FP8BlockLinear(packed))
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
                scale_name = name + "_scale_inv"
                if src.dtype == torch.float8_e4m3fn:
                    if model.config.loop is not None and index.get(scale_name) != shard:
                        raise ValueError(f"Expected {scale_name} in {shard}")
                    scale = reader.get_tensor(scale_name)
                    if dest.dtype != torch.bfloat16:
                        raise ValueError(f"Expected BF16 destination for {name}")
                    if model.config.loop is not None:
                        _load_mxfp8(name, dest, src, scale)
                        continue
                    from loom.kernels.moe.weights.fp8_block import FP8BlockWeight

                    packed = FP8BlockWeight(
                        src.to(device).unsqueeze(0), scale.to(device).unsqueeze(0)
                    )
                    packed._decode_into(dest.unsqueeze(0))
                elif (
                    src.dtype == dest.dtype
                    and not isinstance(dest, BlockScaledTensor)
                    and scale_name not in index
                ):
                    dest.copy_(src)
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
        raise ValueError("GLM requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("GLM requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("GLM requires Blackwell for sparse attention indexing")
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
