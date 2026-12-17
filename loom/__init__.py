"""Loom's standalone PyTorch training engine."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .numerics import DType, ParameterNumerics
from .parallelism import Parallelism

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
    from .engine import Microbatch
    from .kernels.logprobs import logprobs_extract
    from .kernels.rounding_rng import SeedGenerator
    from .layers.lora_config import LoRAConfig
    from .train import Trainer, TrainingConfig

__all__ = [
    "BlockScaledTensor",
    "DType",
    "LoRAConfig",
    "Microbatch",
    "Trainer",
    "TrainingConfig",
    "Parallelism",
    "ParameterNumerics",
    "SeedGenerator",
    "logprobs_extract",
]


def __getattr__(name: str) -> object:
    # Configuration and Modal launchers can import Loom without loading Torch.
    if name == "Microbatch":
        from .engine import Microbatch

        return Microbatch
    if name in {"Trainer", "TrainingConfig"}:
        from .train import Trainer, TrainingConfig

        return Trainer if name == "Trainer" else TrainingConfig
    if name == "BlockScaledTensor":
        from .block_scaled_tensor import BlockScaledTensor

        return BlockScaledTensor
    if name == "LoRAConfig":
        from .layers.lora_config import LoRAConfig

        return LoRAConfig
    if name == "logprobs_extract":
        from .kernels.logprobs import logprobs_extract

        return logprobs_extract
    if name == "SeedGenerator":
        from .kernels.rounding_rng import SeedGenerator

        return SeedGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
