"""Causal language models and training presets."""

from typing import TYPE_CHECKING

from ..presets import ModelPreset
from .deepseek_v41.checkpoint import PRESETS as _deepseek_v41
from .glm5.checkpoint import PRESETS as _glm5
from .gpt_oss.checkpoint import PRESETS as _gpt_oss
from .inkling2.checkpoint import PRESETS as _inkling2
from .kimi_k2.checkpoint import PRESETS as _kimi_k2
from .kimi_k3.checkpoint import PRESETS as _kimi_k3
from .mistral5.checkpoint import PRESETS as _mistral5
from .muse_glimmer.checkpoint import PRESETS as _muse_glimmer
from .qwen3.checkpoint import PRESETS as _qwen3
from .qwen3_5.checkpoint import PRESETS as _qwen3_5
from .qwen4.checkpoint import PRESETS as _qwen4

PRESETS: dict[str, ModelPreset] = {
    **_gpt_oss,
    **_qwen3,
    **_inkling2,
    **_qwen3_5,
    **_qwen4,
    **_deepseek_v41,
    **_kimi_k2,
    **_kimi_k3,
    **_glm5,
    **_mistral5,
    **_muse_glimmer,
}
MODEL_NAMES = tuple(PRESETS)
_NAMES_BY_CHECKPOINT = {preset.checkpoint: name for name, preset in PRESETS.items()}

if TYPE_CHECKING:
    from .base import Model
    from .factory import build_model

__all__ = ["MODEL_NAMES", "PRESETS", "Model", "ModelPreset", "build_model"]


def __getattr__(name: str) -> object:
    if name == "Model":
        from .base import Model

        return Model
    if name == "build_model":
        from .factory import build_model

        return build_model
    raise AttributeError(name)
