from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import (
        GptOss,
        build_gpt_oss,
        configure_gpt_oss_training,
        gpt_oss_config,
    )

__all__ = [
    "GptOss",
    "build_gpt_oss",
    "configure_gpt_oss_training",
    "gpt_oss_config",
]


def __getattr__(name: str) -> object:
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
