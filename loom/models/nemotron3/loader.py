"""Load the Nemotron causal backbone, streaming each rank's local experts."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.hardware import require_training_gpu
from loom.parallelism import owned_expert_range

from .checkpoint import Nemotron3Preset

if TYPE_CHECKING:
    from loom.parallelism import Parallelism

    from .model import Nemotron3


def _destinations(model: Nemotron3) -> tuple[dict[str, Tensor], set[str]]:
    """Map checkpoint names to local storage, and name the experts on EP peers."""
    from .moe import Experts

    tensors = model.state_dict(keep_vars=True)
    remote = set()
    for name, experts in model.named_modules():
        if not isinstance(experts, Experts):
            continue
        start, stop = experts.expert_range
        for projection in ("up_proj", "down_proj"):
            bank = tensors.pop(f"{name}.{projection}")
            for expert in range(experts.total_experts):
                key = f"{name}.{expert}.{projection}.weight"
                if start <= expert < stop:
                    tensors[key] = bank[expert - start]
                else:
                    remote.add(key)
    return tensors, remote


@torch.no_grad()
def load_weights(
    model: Nemotron3,
    directory: Path,
    device: torch.device,
    *,
    stage_dense: bool = False,
) -> None:
    """Load local checkpoint tensors. With stage_dense, apply FSDP before forwarding."""
    from safetensors import safe_open

    if stage_dense:
        # EP configures its banks before FSDP. Keep the remaining decoder
        # weights file-backed until FSDP moves and shards each layer.
        for module in (
            model.backbone.embeddings,
            model.backbone.norm_f,
            model.lm_head,
            *model.expert_banks(),
        ):
            module.to_empty(device=device)
    else:
        model.to_empty(device=device)
    tensors, remote = _destinations(model)
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        # Nano 4B ships one file without an index.
        with safe_open(directory / "model.safetensors", framework="pt") as reader:
            index = dict.fromkeys(reader.keys(), "model.safetensors")
    # Super and Ultra also ship a multi-token prediction head that the causal
    # decoder never runs. Any other unread tensor means the layout has changed.
    unread = index.keys() - tensors.keys() - remote
    if unknown := sorted(name for name in unread if not name.startswith("mtp.")):
        raise ValueError(f"Unexpected Nemotron tensors {unknown[:8]}")
    shards: dict[str, list[str]] = defaultdict(list)
    for name in tensors:
        if name not in index:
            raise ValueError(f"Missing Nemotron tensor {name}")
        shard = index[name]
        if not shard or Path(shard).name != shard:
            raise ValueError(f"Invalid Nemotron shard {shard!r}")
        shards[shard].append(name)

    def load(shard: str) -> None:
        # Gradient mode is per thread.
        with (
            torch.no_grad(),
            safe_open(directory / shard, framework="pt", device="cpu") as reader,
        ):
            available = set(reader.keys())
            for name in shards[shard]:
                if name not in available:
                    raise ValueError(f"Missing Nemotron tensor {name} in {shard}")
                src = reader.get_tensor(name)
                dst = tensors[name]
                # A_log and D ship in FP32 on Nano 30B and in BF16 elsewhere.
                # Loom keeps them in FP32, so the only cast here is lossless.
                if src.shape != dst.shape or not (
                    src.dtype == dst.dtype
                    or (src.dtype == torch.bfloat16 and dst.dtype == torch.float32)
                ):
                    raise ValueError(
                        f"Invalid Nemotron tensor {name}: {src.shape}, {src.dtype}; "
                        f"expected {dst.shape}, {dst.dtype}"
                    )
                if dst.is_meta:
                    owner, _, leaf = name.rpartition(".")
                    value = src.to(dtype=dst.dtype)
                    if isinstance(dst, nn.Parameter):
                        value = nn.Parameter(value, requires_grad=dst.requires_grad)
                    setattr(model.get_submodule(owner), leaf, value)
                else:
                    dst.copy_(src)

    # Ultra is a terabyte in 225 shards. Reading several at once keeps a
    # network volume busy; one stream at a time takes most of an hour.
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(load, shards))


def build_nemotron3(
    preset: Nemotron3Preset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    parallelism: Parallelism | None,
) -> Nemotron3:
    from .model import Nemotron3

    if dtype != torch.bfloat16:
        raise ValueError("Nemotron 3 requires BF16 activations")
    if device.type != "meta":
        require_training_gpu(device)
        if weights != "pretrained":
            raise ValueError("Nemotron 3 requires pretrained weights")
    if not preset.has_experts and parallelism is not None and parallelism.ep > 1:
        raise ValueError("Nemotron 3 Nano 4B is dense and requires EP1")

    c = preset.layout
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Nemotron3(c, owned_expert_range(c.n_routed_experts, parallelism))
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
        load_weights(
            model,
            Path(path),
            device,
            stage_dense=parallelism is not None and parallelism.fsdp > 1,
        )
    return model.requires_grad_(False)
