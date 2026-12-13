"""Released Qwen3.5 dense text layouts, including compatible revisions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..base import ModelPreset

if TYPE_CHECKING:
    from transformers import Qwen3_5TextConfig

    from loom.parallelism import Parallelism

    from .model import Qwen3_5


class HybridPreset(ModelPreset, ABC):
    """Frozen BF16 text models with interleaved attention and Gated DeltaNet."""

    @abstractmethod
    def build(self, parallelism: Parallelism | None) -> Qwen3_5: ...


@dataclass(frozen=True, kw_only=True)
class Qwen3_5Preset(HybridPreset):
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    linear_num_value_heads: int = 32
    tie_word_embeddings: bool = False

    def build(self, parallelism: Parallelism | None) -> Qwen3_5:
        from .model import Qwen3_5

        if parallelism and parallelism.ep != 1:
            raise ValueError("Dense Qwen requires EP1")
        return Qwen3_5.dense(self.config())

    def config(self) -> Qwen3_5TextConfig:
        from transformers import Qwen3_5TextConfig

        return Qwen3_5TextConfig(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            linear_num_value_heads=self.linear_num_value_heads,
            tie_word_embeddings=self.tie_word_embeddings,
            eos_token_id=248044,
            max_position_embeddings=262144,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
            use_cache=False,
        )


PRESETS = {
    "qwen3.5-0.8b": Qwen3_5Preset(
        "Qwen/Qwen3.5-0.8B",
        "2fc06364715b967f1860aea9cf38778875588b17",
        hidden_size=1024,
        intermediate_size=3584,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        linear_num_value_heads=16,
        tie_word_embeddings=True,
    ),
    "qwen3.5-2b": Qwen3_5Preset(
        "Qwen/Qwen3.5-2B",
        "15852e8c16360a2fea060d615a32b45270f8a8fc",
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        linear_num_value_heads=16,
        tie_word_embeddings=True,
    ),
    "qwen3.5-4b": Qwen3_5Preset(
        "Qwen/Qwen3.5-4B",
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        tie_word_embeddings=True,
    ),
    "qwen3.5-9b": Qwen3_5Preset(
        "Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
    ),
    "qwen3.5-9b-base": Qwen3_5Preset(
        "Qwen/Qwen3.5-9B-Base",
        "68c46c4b3498877f3ef123c856ecfde50c39f404",
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
    ),
    "qwen3.5-27b": Qwen3_5Preset(
        "Qwen/Qwen3.5-27B",
        "81a287ca484a5e71148f5beb7f367bb5286d70f9",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        linear_num_value_heads=48,
    ),
    "qwen3.6-27b": Qwen3_5Preset(
        "Qwen/Qwen3.6-27B",
        "1cda14dd71a3f47115850eb790f416f165da1cb5",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        linear_num_value_heads=48,
    ),
    "qwen3.8-27b": Qwen3_5Preset(
        "Qwen/Qwen3.8-27B",
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        linear_num_value_heads=48,
    ),
}
