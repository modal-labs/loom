"""Loom's standalone PyTorch training engine."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .numerics import DType, ParameterNumerics
from .parallelism import Parallelism

# Match the default ignore_index in PyTorch cross entropy.
IGNORE_INDEX = -100

# Packed batches and routed expert counts change allocation sizes every layer.
# Set the default before importing torch, preserving explicit allocator options.
_allocator = os.environ.get(
    "PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
)
if "expandable_segments" not in _allocator:
    _allocator += ",expandable_segments:True"
# Large AdamW shards live for the entire run. Power-of-two rounding would
# reserve 1 GiB for each 576 MiB expert moment on a 32-way GLM Flash run.
if "pinned_max_round_threshold_mb" not in _allocator:
    _allocator += ",pinned_max_round_threshold_mb:256"
os.environ["PYTORCH_ALLOC_CONF"] = _allocator.lstrip(",")

if TYPE_CHECKING:
    from .block_scaled_tensor import BlockScaledTensor
    from .checkpoint import LoRASnapshot
    from .engine import Microbatch
    from .kernels.logprobs import logprobs_extract
    from .kernels.rounding import RoundingKey
    from .layers.lora_config import LoRAConfig
    from .loss import LossChunk, MicrobatchResult
    from .train import LossReduction, Trainer, TrainingConfig

__all__ = [
    "BlockScaledTensor",
    "DType",
    "IGNORE_INDEX",
    "LoRAConfig",
    "LoRASnapshot",
    "LossChunk",
    "LossReduction",
    "Microbatch",
    "MicrobatchResult",
    "Trainer",
    "TrainingConfig",
    "Parallelism",
    "ParameterNumerics",
    "RoundingKey",
    "logprobs_extract",
]


def __getattr__(name: str) -> object:
    # Configuration and Modal launchers can import Loom without loading Torch.
    if name == "LoRASnapshot":
        from .checkpoint import LoRASnapshot

        return LoRASnapshot
    if name == "Microbatch":
        from .engine import Microbatch

        return Microbatch
    if name in {"LossChunk", "MicrobatchResult"}:
        from . import loss

        return getattr(loss, name)
    if name in {"LossReduction", "Trainer", "TrainingConfig"}:
        from . import train

        return getattr(train, name)
    if name == "BlockScaledTensor":
        from .block_scaled_tensor import BlockScaledTensor

        return BlockScaledTensor
    if name == "LoRAConfig":
        from .layers.lora_config import LoRAConfig

        return LoRAConfig
    if name == "logprobs_extract":
        from .kernels.logprobs import logprobs_extract

        return logprobs_extract
    if name == "RoundingKey":
        from .kernels.rounding import RoundingKey

        return RoundingKey
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
