"""Inkling 2 metadata for Miles versions without native configuration support."""

from __future__ import annotations

from transformers import AutoConfig, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from loom.models.inkling2.model import Inkling2

ATTENTION = tuple(
    f"model.llm.layers.*.attn.{name}" for name in Inkling2.lora_attention_targets
)
UNEMBED = Inkling2.lora_unembed_target


class Inkling2Config(PreTrainedConfig):
    model_type = "inkling2"
    text_config: PreTrainedConfig | dict | None = None

    def __post_init__(self, **kwargs: object) -> None:
        if isinstance(self.text_config, dict):
            self.text_config = PreTrainedConfig(**self.text_config)
        super().__post_init__(**kwargs)


class Inkling2LoopConfig(Inkling2Config):
    model_type = "inkling2_loop"


def register_configs() -> None:
    """Miles reads num_hidden_layers via AutoConfig before selecting the actor."""
    for cls in (Inkling2Config, Inkling2LoopConfig):
        if cls.model_type not in CONFIG_MAPPING:
            AutoConfig.register(cls.model_type, cls)


def local_preset(config: PreTrainedConfig) -> str | None:
    depth = getattr(config.get_text_config(), "num_hidden_layers", None)
    if config.model_type == "inkling2" and depth == 48:
        return "inkling-2-small"
    if config.model_type == "inkling2_loop" and depth == 24:
        # Mini Base stops at <|endoftext|>, Mini at <|content_model_end_sampling|>.
        base = getattr(config, "eos_token_id", None) == 199999
        return "inkling-2-mini-base" if base else "inkling-2-mini"
    return None


def resolve_targets(
    requested: list[str] | None, exclusions: list[str] | None
) -> list[str]:
    """Expand supported groups to the native paths shared with rollout."""
    groups = {"attn": ATTENTION, "unembed": (UNEMBED,)}

    def expand(names: list[str]) -> set[str]:
        return {path for name in names for path in groups.get(name, (name,))}

    selected = expand(requested or list(groups))
    excluded = expand(exclusions or [])
    targets = (*ATTENTION, UNEMBED)
    if not excluded.issubset(targets):
        raise ValueError("Unsupported Inkling 2 LoRA exclusion")
    selected -= excluded
    validate_targets(selected)
    return [path for path in targets if path in selected]


def validate_targets(selected: set[str]) -> None:
    if selected not in (set(ATTENTION), {UNEMBED}, {*ATTENTION, UNEMBED}):
        raise ValueError(
            "Inkling 2 LoRA requires all attention projections, unembed, or both"
        )
