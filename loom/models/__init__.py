"""Causal language models and training presets."""

from .base import Model
from .factory import (
    GPT_OSS_PRESETS,
    MODEL_NAMES,
    PRESETS,
    QWEN3_PRESETS,
    build_model,
)

__all__ = [
    "GPT_OSS_PRESETS",
    "MODEL_NAMES",
    "PRESETS",
    "QWEN3_PRESETS",
    "Model",
    "build_model",
]
