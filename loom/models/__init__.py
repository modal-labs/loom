"""Causal language models and training presets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import BuildOptions, Model, ModelPreset

if TYPE_CHECKING:
    from .factory import MODEL_NAMES, PRESETS, build_model

__all__ = [
    "MODEL_NAMES",
    "PRESETS",
    "BuildOptions",
    "Model",
    "ModelPreset",
    "build_model",
]


def __getattr__(name: str) -> object:
    # Importing a single model shouldn't load the entire preset registry.
    if name in {"MODEL_NAMES", "PRESETS", "build_model"}:
        from . import factory

        return getattr(factory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
