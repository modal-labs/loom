"""Pinned GPT-OSS releases and their offline text configurations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from transformers import GptOssConfig

from loom.hardware import require_training_gpu

from ..base import BuildOptions, ModelPreset

if TYPE_CHECKING:
    from .model import GptOss


@dataclass(frozen=True)
class GptOssPreset(ModelPreset):
    num_hidden_layers: int
    num_local_experts: int

    supports_full_finetuning = True
    has_experts = True

    def build(self, options: BuildOptions) -> GptOss:
        from .loader import load_pretrained
        from .model import GptOss

        if options.device.type != "meta":
            require_training_gpu(options.device)
        if options.weights != "pretrained":
            return GptOss(self.config(), device=options.device, dtype=options.dtype)
        return load_pretrained(self, options)

    def config(self) -> GptOssConfig:
        # Both releases share the same attention, expert widths and YaRN settings.
        return GptOssConfig(
            num_hidden_layers=self.num_hidden_layers,
            num_local_experts=self.num_local_experts,
            num_experts_per_tok=4,
            router_aux_loss_coef=0.9,
            hidden_size=2880,
            intermediate_size=2880,
            vocab_size=201088,
            head_dim=64,
            num_attention_heads=64,
            num_key_value_heads=8,
            pad_token_id=199999,
            eos_token_id=200002,
            use_cache=False,
        )

    @property
    def tokenizer_source(self) -> tuple[str, str]:
        # Both sizes share the same Harmony vocabulary and chat template.
        base = PRESETS["gpt-oss-20b"]
        return base.checkpoint, base.revision


PRESETS = {
    "gpt-oss-20b": GptOssPreset(
        checkpoint="openai/gpt-oss-20b",
        revision="6cee5e81ee83917806bbde320786a8fb61efebee",
        num_hidden_layers=24,
        num_local_experts=32,
    ),
    "gpt-oss-120b": GptOssPreset(
        checkpoint="openai/gpt-oss-120b",
        revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        num_hidden_layers=36,
        num_local_experts=128,
    ),
}


def gpt_oss_config(name: str) -> GptOssConfig:
    if (preset := PRESETS.get(name)) is None:
        raise ValueError(f"Unknown GPT-OSS model {name!r}")
    return preset.config()
