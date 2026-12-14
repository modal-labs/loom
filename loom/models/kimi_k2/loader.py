"""Stream the NVIDIA Kimi K2.6 text decoder and rank-local ModelOpt experts."""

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
from .checkpoint import KimiK2Config

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .checkpoint import KimiK2Preset
    from .model import KimiK2


@torch.no_grad()
def load_weights(model: KimiK2, directory: Path, device: torch.device) -> None:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    model.to_empty(device=device)
    shards: dict[str, dict[str, Tensor]] = defaultdict(dict)

    def add(name: str, dest: Tensor) -> None:
        key = "language_model." + name
        filename = index[key]
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid Kimi checkpoint shard {filename!r}")
        shards[filename][key] = dest

    for name, param in model.named_parameters():
        if not isinstance(param, BlockScaledTensor):
            add(name, param)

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
                prefix = f"{path}.{expert}.{name}."
                add(prefix + "weight", weight.blocks[local, rows])
                add(prefix + "weight_scale", weight.scales[local, rows])
                add(prefix + "weight_scale_2", scale[local])

    for filename, parts in shards.items():
        with safe_open(directory / filename, framework="pt", device="cpu") as reader:
            # Read local tensors in file order, skipping vision and remote experts.
            for key in reader.offset_keys():
                dest = parts.pop(key, None)
                if dest is None:
                    continue
                src = reader.get_tensor(key)
                expected = (
                    torch.bfloat16
                    if key.endswith(".e_score_correction_bias")
                    else dest.dtype
                )
                if src.shape != dest.shape or src.dtype != expected:
                    raise ValueError(
                        f"Invalid Kimi tensor {key}: {src.shape}, {src.dtype}"
                    )
                dest.copy_(src, non_blocking=True)
            if parts:
                raise ValueError(
                    f"Missing Kimi tensor {next(iter(parts))} in {filename}"
                )
    for outer, gate_up_scale, down_scale in scales:
        if not torch.equal(outer[0], outer[1]):
            raise ValueError("NVFP4 gate and up must share weight_scale_2 per expert")
        gate_up_scale.copy_(outer[0], non_blocking=True)
        down_scale.copy_(outer[2], non_blocking=True)


def build_kimi_k2(
    preset: KimiK2Preset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
) -> KimiK2:
    from .model import KimiK2

    if dtype != torch.bfloat16:
        raise ValueError("Kimi K2.6 requires BF16 activations")
    if device.type != "meta":
        if weights != "pretrained":
            raise ValueError("Kimi K2.6 requires pretrained weights")
        if require_training_gpu(device) != "blackwell":
            raise ValueError("Kimi K2.6 requires Blackwell for native NVFP4 experts")
    c = KimiK2Config()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = KimiK2(c, owned_expert_range(c.n_routed_experts, parallelism))
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type != "meta":
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            preset.checkpoint,
            revision=preset.revision,
            allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
        )
        load_weights(model, Path(path), device)
    return model.requires_grad_(False)
