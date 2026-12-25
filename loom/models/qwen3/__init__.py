from typing import TYPE_CHECKING

from .checkpoint import PRESETS

if TYPE_CHECKING:
    from .loader import load_pretrained
    from .model import Qwen3

__all__ = ["PRESETS", "Qwen3", "load_pretrained"]


def __getattr__(name: str) -> object:
    if name == "Qwen3":
        from .model import Qwen3

        return Qwen3
    if name == "load_pretrained":
        from .loader import load_pretrained

        return load_pretrained
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
