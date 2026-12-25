"""Pinned dense Qwen3 checkpoints and their offline text configurations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from loom.hardware import require_training_gpu

from ..base import BuildOptions, ModelPreset

if TYPE_CHECKING:
    from transformers import Qwen3Config

    from .model import Qwen3


@dataclass(frozen=True)
class Qwen3Preset(ModelPreset):
    hidden_size: int
    intermediate_size: int
    tie_word_embeddings: bool
    fp8: bool = False

    @property
    def supports_full_finetuning(self) -> bool:
        return not self.fp8

    def build(self, options: BuildOptions) -> Qwen3:
        from .loader import fp8_model, load_pretrained
        from .model import Qwen3

        device, dtype = options.device, options.dtype
        if options.parallelism and options.parallelism.ep != 1:
            raise ValueError("Dense Qwen3 requires EP1")
        if self.fp8:
            if dtype != torch.bfloat16:
                raise ValueError("Qwen3 FP8 requires BF16 activations")
            if device.type == "meta" and options.directory is None:
                model = fp8_model(self.config(), device, self.checkpoint)
                if options.weights == "pretrained":
                    model.base_model_name_or_path = self.checkpoint
                    model.base_model_revision = self.revision
                return model
            if options.weights != "pretrained":
                raise ValueError("Qwen3 FP8 requires pretrained weights")
        if device.type != "meta":
            require_training_gpu(device)
        if options.weights == "pretrained":
            if options.directory is not None:
                return load_pretrained(options.directory, device, dtype)
            return load_pretrained(
                self.checkpoint, device, dtype, revision=self.revision
            )
        return Qwen3(self.config(), device=device, dtype=dtype)

    def config(self) -> Qwen3Config:
        from transformers import Qwen3Config

        config = Qwen3Config(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            tie_word_embeddings=self.tie_word_embeddings,
            num_hidden_layers=36,
            max_window_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            bos_token_id=151643,
            eos_token_id=151645,
            max_position_embeddings=40960,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
            use_cache=False,
        )
        if self.fp8:
            config.quantization_config = {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            }
        return config


_4B = Qwen3Preset(
    "Qwen/Qwen3-4B",
    "1cfa9a7208912126459214e8b04321603b3df60c",
    hidden_size=2560,
    intermediate_size=9728,
    tie_word_embeddings=True,
)
_8B = Qwen3Preset(
    "Qwen/Qwen3-8B",
    "b968826d9c46dd6066d109eabc6255188de91218",
    hidden_size=4096,
    intermediate_size=12288,
    tie_word_embeddings=False,
)

PRESETS = {
    "qwen3-4b": _4B,
    "qwen3-8b": _8B,
    "qwen3-4b-fp8": replace(
        _4B,
        checkpoint="Qwen/Qwen3-4B-FP8",
        revision="96b30dc13593a244a5e59e84687309f53c375cfa",
        fp8=True,
    ),
    "qwen3-8b-fp8": replace(
        _8B,
        checkpoint="Qwen/Qwen3-8B-FP8",
        revision="220b46e3b2180893580a4454f21f22d3ebb187d3",
        fp8=True,
    ),
}
