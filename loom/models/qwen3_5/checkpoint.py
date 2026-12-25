"""Released Qwen3.5 dense and sparse text layouts, including compatible revisions."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from loom.parallelism import owned_expert_range

from ..base import BuildOptions, ModelPreset
from ..snapshot import build_pretrained
from ..vision import ImageTower, VisionCheckpoint

IMAGE_TOKEN_ID = 248056

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

    from loom.parallelism import Parallelism

    from .model import Qwen3_5
    from .sparse import Qwen3_5Moe


class HybridPreset(ModelPreset):
    """BF16 text models with interleaved attention and Gated DeltaNet."""

    recurrent_chunk_size = 64

    def build(self, options: BuildOptions) -> Qwen3_5:
        from .loader import load_weights

        return build_pretrained(
            self, options, lambda: self.create(options.parallelism), load_weights
        )

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower:
        from .vision import build_vision

        return build_vision(checkpoint, device)

    @abstractmethod
    def create(self, parallelism: Parallelism | None) -> Qwen3_5: ...


@dataclass(frozen=True, kw_only=True)
class Qwen3_5Preset(HybridPreset):
    supports_full_finetuning = True
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    linear_num_value_heads: int = 32
    tie_word_embeddings: bool = False

    def create(self, parallelism: Parallelism | None) -> Qwen3_5:
        from .model import Qwen3_5

        if parallelism and parallelism.ep != 1:
            raise ValueError("Dense Qwen requires EP1")
        return Qwen3_5(self.config())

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


@dataclass(frozen=True, kw_only=True)
class Qwen3_5MoePreset(HybridPreset):
    supports_full_finetuning = True
    has_experts = True
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    linear_num_value_heads: int = 32
    moe_intermediate_size: int = 512
    num_experts: int = 256
    num_experts_per_tok: int = 8

    def create(self, parallelism: Parallelism | None) -> Qwen3_5Moe:
        from .sparse import Qwen3_5Moe

        config = self.config()
        return Qwen3_5Moe(config, owned_expert_range(config.num_experts, parallelism))

    def config(self) -> Qwen3_5MoeTextConfig:
        from transformers import Qwen3_5MoeTextConfig

        return Qwen3_5MoeTextConfig(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=2,
            linear_num_value_heads=self.linear_num_value_heads,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.moe_intermediate_size,
            num_experts=self.num_experts,
            num_experts_per_tok=self.num_experts_per_tok,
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
    "qwen3.5-35b-a3b": Qwen3_5MoePreset(
        "Qwen/Qwen3.5-35B-A3B",
        "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    ),
    "qwen3.6-35b-a3b": Qwen3_5MoePreset(
        "Qwen/Qwen3.6-35B-A3B",
        "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
    ),
    "qwen3.5-122b-a10b": Qwen3_5MoePreset(
        "Qwen/Qwen3.5-122B-A10B",
        "dc4d348443bc740c68e2d77492492c11606384d5",
        hidden_size=3072,
        num_hidden_layers=48,
        num_attention_heads=32,
        linear_num_value_heads=64,
        moe_intermediate_size=1024,
    ),
    "qwen3.5-397b-a17b": Qwen3_5MoePreset(
        "Qwen/Qwen3.5-397B-A17B",
        "8472618112abcbd45acbcdc58436aff4233c23f7",
        hidden_size=4096,
        num_hidden_layers=60,
        num_attention_heads=32,
        linear_num_value_heads=64,
        moe_intermediate_size=1024,
        num_experts=512,
        num_experts_per_tok=10,
    ),
}

# Base checkpoints share the corresponding post-trained model's layout.
for _name, _revision in {
    "qwen3.5-0.8b": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "qwen3.5-2b": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "qwen3.5-4b": "1001bb4d826a52d1f399e183466143f4da7b741b",
    "qwen3.5-9b": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    "qwen3.5-35b-a3b": "0f0813072d2358973511097385626f21fcb6d422",
}.items():
    _preset = PRESETS[_name]
    PRESETS[f"{_name}-base"] = replace(
        _preset, checkpoint=f"{_preset.checkpoint}-Base", revision=_revision
    )
