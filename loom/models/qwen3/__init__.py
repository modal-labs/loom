from typing import TYPE_CHECKING

from .checkpoint import PRESETS

if TYPE_CHECKING:
    from .model import Qwen3, build_qwen3, load_pretrained

__all__ = ["PRESETS", "Qwen3", "build_qwen3", "load_pretrained"]


def __getattr__(name: str) -> object:
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
