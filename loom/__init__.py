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
    os.environ["PYTORCH_ALLOC_CONF"] = f"{_allocator},expandable_segments:True".lstrip(
        ","
    )

if TYPE_CHECKING:
    from .kernels.logprobs import fused_logprobs_extract
    from .kernels.rounding_rng import SeedGenerator
    from .layers.lora_config import LoRAConfig

__all__ = [
    "DType",
    "LoRAConfig",
    "Parallelism",
    "ParameterNumerics",
    "SeedGenerator",
    "fused_logprobs_extract",
]


def __getattr__(name: str) -> object:
    # Configuration and Modal launchers can import Loom without loading Torch.
    if name == "LoRAConfig":
        from .layers.lora_config import LoRAConfig

        return LoRAConfig
    if name == "fused_logprobs_extract":
        from .kernels.logprobs import fused_logprobs_extract

        return fused_logprobs_extract
    if name == "SeedGenerator":
        from .kernels.rounding_rng import SeedGenerator

        return SeedGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
