from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import GptOss

__all__ = ["GptOss"]


def __getattr__(name: str) -> object:
    if name == "GptOss":
        from .model import GptOss

        return GptOss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
