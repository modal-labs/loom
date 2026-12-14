"""Stream only the local text parameters and decode FP8 directly into BF16."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.hardware import require_training_gpu
from loom.parallelism import owned_expert_range

from ..moe import ExpertBank
from .checkpoint import Glm5Preset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Glm5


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
            for name, param in module.named_parameters(recurse=False):
                weights[f"{path}.{name}"] = param
    return weights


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
                if src.dtype == torch.float8_e4m3fn:
                    from loom.kernels.moe.fp8_block import FP8BlockWeight

                    scale = reader.get_tensor(name + "_scale_inv")
                    if dest.dtype != torch.bfloat16:
                        raise ValueError(f"Expected BF16 destination for {name}")
                    packed = FP8BlockWeight(
                        src.to(device).unsqueeze(0), scale.to(device).unsqueeze(0)
                    )
                    packed._decode_into(dest.unsqueeze(0))
                elif src.dtype == dest.dtype:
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
        raise ValueError("GLM-5.3 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("GLM-5.3 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("GLM-5.3 requires Blackwell for sparse attention indexing")
    c = preset.config()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Glm5(c, owned_expert_range(c.n_routed_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = str(directory) if directory else preset.checkpoint
    if directory is None:
        model.base_model_revision = preset.revision
    if device.type != "meta":
        if directory is None:
            from huggingface_hub import snapshot_download

            directory = Path(
                snapshot_download(
                    preset.checkpoint,
                    revision=preset.revision,
                    allow_patterns=[
                        "model*.safetensors",
                        "model.safetensors.index.json",
                    ],
                )
            )
        load_weights(model, directory, device)
    return model.requires_grad_(False)
