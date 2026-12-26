"""Stream the text decoder directly from indexed Hugging Face checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from .. import snapshot
from ..moe import ExpertBank
from .model import Qwen3_5

if TYPE_CHECKING:
    from safetensors import safe_open


def _read_projection(
    bank: ExpertBank, reader: safe_open, key: str, device: torch.device
) -> Tensor:
    """Read only the EP shard and interleave HF gate and up rows once on load."""
    name = key.rsplit(".", 1)[-1]
    if name not in {"gate_up_proj", "down_proj"}:
        raise ValueError(f"unknown expert projection {name!r}")
    target = bank.get_parameter(name)
    stored = reader.get_slice(key)
    if tuple(stored.get_shape()) != (bank.total_experts, *target.shape[1:]):
        raise ValueError(f"wrong checkpoint shape for expert projection {key}")
    shard = stored[slice(*bank.expert_range)]
    if shard.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported checkpoint dtype for {key}: {shard.dtype}")
    data = shard.to(device=device, dtype=target.dtype)
    if name == "gate_up_proj":
        data = (
            data.unflatten(1, (2, bank.intermediate_size)).transpose(1, 2).flatten(1, 2)
        )
    return data


@torch.no_grad()
def load_weights(model: Qwen3_5, directory: Path, device: torch.device) -> None:
    index = snapshot.WeightIndex(directory)
    tied = model.backbone.config.tie_word_embeddings
    pieces = model.checkpoint_parts(device)
    shards = {key: part for parts in pieces.values() for key, part in parts.items()}
    parameters = {}
    per_expert_targets: dict[str, Tensor] = {}
    weight_map = index.weight_map
    for key, tensor in model.state_dict().items():
        if key in pieces or (tied and key == "lm_head.weight"):
            continue
        prefix, _, leaf = key.rpartition(".")
        owner = model.get_submodule(prefix) if prefix else model
        if (
            isinstance(owner, ExpertBank)
            and leaf in ("gate_up_proj", "down_proj")
            and weight_map is not None
            and key not in weight_map
        ):
            # Per-expert HF checkpoint layout (experts.{e}.{gate,up,down}_proj.weight).
            buf = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
            owner.register_parameter(
                leaf, torch.nn.Parameter(buf, requires_grad=tensor.requires_grad)
            )
            start, stop = owner.expert_range
            for local_i, e in enumerate(range(start, stop)):
                if leaf == "gate_up_proj":
                    per_expert_targets[f"{prefix}.{e}.gate_proj.weight"] = buf[
                        local_i, 0::2
                    ]
                    per_expert_targets[f"{prefix}.{e}.up_proj.weight"] = buf[
                        local_i, 1::2
                    ]
                else:
                    per_expert_targets[f"{prefix}.{e}.down_proj.weight"] = buf[local_i]
            continue
        # Keep higher precision decay and normalization vectors where supplied.
        dtypes = (
            (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            if tensor.ndim == 1 and tensor.is_floating_point()
            else ()
        )
        parameters[key] = snapshot.ParameterTarget(model, key, device, dtypes)

    def read(reader: safe_open, key: str, target: Tensor) -> Tensor:
        if key in parameters:
            owner = model.get_submodule(key.rpartition(".")[0])
            if isinstance(owner, ExpertBank):
                return _read_projection(owner, reader, key, device)
        value = reader.get_tensor(key)
        if value.is_floating_point() != target.is_floating_point():
            raise ValueError(f"Invalid Qwen tensor {key}: {value.dtype}")
        return value if value.ndim == 1 else value.to(target.dtype)

    index.load(parameters | shards | per_expert_targets, read=read)
    if tied:
        model.lm_head.weight = model.backbone.embed_tokens.weight
    if pieces and dist.is_initialized():
        # Only the host's writer loaded the split tensors into shared memory.
        dist.barrier()
