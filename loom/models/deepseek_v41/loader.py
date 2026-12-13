"""Load only the local text tensors from the unconverted DeepSeek release."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.host_memory import host_writer
from loom.parallelism import owned_expert_range

from .checkpoint import DeepseekV41Config, DeepseekV41Preset
from .engram import Engram

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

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
    tiles = weight.view(m // 32, 32, n // 32, 32).float()
    return tiles.mul_(scale.float()[:, None, :, None]).view(m, n).bfloat16()


def _expert_parts(model: DeepseekV41) -> dict[str, Tensor]:
    parts = {}
    for i, block in enumerate(model.decoder_layers()):
        bank = block.ffn.experts
        for key, weight, rows in (
            ("w1", bank.gate_up_proj, slice(0, None, 2)),
            ("w3", bank.gate_up_proj, slice(1, None, 2)),
            ("w2", bank.down_proj, slice(None)),
        ):
            assert isinstance(weight, BlockScaledTensor)
            for offset, expert in enumerate(range(*bank.expert_range)):
                name = f"layers.{i}.ffn.experts.{expert}.{key}"
                parts[name + ".weight"] = weight.blocks[offset, rows].flatten(1)
                parts[name + ".scale"] = weight.scales[offset, rows]
    return parts


@torch.no_grad()
def load_weights(model: DeepseekV41, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for block in model.decoder_layers():
        block.ffn.experts.allocate(device)
        if isinstance(block.engram, Engram):
            block.engram.prepare_host(directory, device)

    parts = _expert_parts(model)
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, param in model.named_parameters():
        if isinstance(param, BlockScaledTensor):
            continue
        if name in model.host_parameter_names:
            if not host_writer(param):
                continue
            parts[name] = param
        else:
            by_file[index["head.weight" if name == "lm_head.weight" else name]].append(
                name
            )
    for key in parts:
        by_file[index[key]].append(key)

    for filename, keys in by_file.items():
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid DeepSeek checkpoint shard {filename!r}")
        with safe_open(directory / filename, framework="pt", device="cpu") as shard:
            for name in keys:
                key = "head.weight" if name == "lm_head.weight" else name
                tensor = shard.get_tensor(key)
                if name in parts:
                    dst = parts[name]
                    if dst.dtype == torch.uint8:
                        expected = (
                            torch.int8
                            if name.endswith(".weight")
                            else torch.float8_e8m0fnu
                        )
                        if tensor.dtype != expected:
                            raise ValueError(f"Expected {expected} for {key}")
                        tensor = tensor.view(torch.uint8)
                    if dst.shape != tensor.shape or dst.dtype != tensor.dtype:
                        raise ValueError(f"Invalid packed tensor {key}")
                    dst.copy_(tensor)
                    continue
                target = model.get_parameter(name)
                if tensor.shape != target.shape:
                    raise ValueError(f"Invalid tensor shape for {key}")
                value = tensor.to(device)
                if tensor.dtype == torch.float8_e4m3fn:
                    scale = shard.get_tensor(key.removesuffix(".weight") + ".scale")
                    value = _dense(value, scale.to(device))
                if value.dtype != target.dtype:
                    raise ValueError(
                        f"Expected {target.dtype} for {key}, got {value.dtype}"
                    )
                parent, _, leaf = name.rpartition(".")
                setattr(
                    model.get_submodule(parent),
                    leaf,
                    nn.Parameter(value, requires_grad=False),
                )
    if dist.is_initialized():
        dist.barrier()


def build_deepseek(
    preset: DeepseekV41Preset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
) -> DeepseekV41:
    from .model import DeepseekV41

    if dtype != torch.bfloat16:
        raise ValueError("DeepSeek V4.1 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("DeepSeek V4.1 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError(
                "DeepSeek V4.1 requires Blackwell for native MXFP4 experts"
            )
    c = DeepseekV41Config()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = DeepseekV41(c, owned_expert_range(c.n_routed_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type != "meta":
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(
                preset.checkpoint,
                revision=preset.revision,
                allow_patterns=[
                    "model*.safetensors",
                    "model.safetensors.index.json",
                    "tokenizer.json",
                ],
            )
        )
        load_weights(model, directory, device)
    return model.requires_grad_(False)
