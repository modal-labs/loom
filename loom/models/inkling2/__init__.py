"""Inkling 2 Mini and Small text decoders."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Inkling2, build_inkling2

__all__ = ["Inkling2", "build_inkling2"]


def __getattr__(name: str) -> object:
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
