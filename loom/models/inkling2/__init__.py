"""Inkling 2 Mini and Small text decoders."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Inkling2

__all__ = ["Inkling2"]


def __getattr__(name: str) -> object:
    if name == "Inkling2":
        from .model import Inkling2

        return Inkling2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
