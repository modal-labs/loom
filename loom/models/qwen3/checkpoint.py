"""Pinned dense Qwen3 checkpoints and their offline text configurations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from loom.presets import ModelPreset

if TYPE_CHECKING:
    import torch
    from transformers import Qwen3Config

    from .model import Qwen3


@dataclass(frozen=True)
class Qwen3Preset(ModelPreset):
    max_context_length = 40960

    hidden_size: int
    intermediate_size: int
    tie_word_embeddings: bool
    fp8: bool = False

    @property
    def supports_full_finetuning(self) -> bool:
        return not self.fp8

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
            max_position_embeddings=self.max_context_length,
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


def fp8_model(
    config: Qwen3Config,
    device: torch.device,
    checkpoint: str | Path,
    revision: str | None = None,
) -> Qwen3:
    """Install packed linears on a meta decoder before reading any weights."""
    import torch
    from torch import nn

    from loom.block_scaled_tensor import BlockScaledTensor
    from loom.layers.linear import FP8BlockLinear
    from loom.numerics import DType

    from .model import Qwen3

    quant = config.quantization_config
    if (
        quant.get("fmt", "e4m3") != "e4m3"
        or quant.get("weight_block_size") != [128, 128]
        or quant.get("activation_scheme", "dynamic") != "dynamic"
    ):
        raise ValueError("Qwen3 FP8 requires dynamic E4M3 with 128x128 weight blocks")
    model = Qwen3(config, device="meta", dtype=torch.bfloat16)
    for name, layer in tuple(model.named_modules()):
        if not isinstance(layer, nn.Linear) or name == "lm_head":
            continue
        n, k = layer.weight.shape
        if layer.bias is not None or n % 128 or k % 128:
            raise ValueError(f"Unsupported Qwen3 FP8 projection {name}")
        weight = BlockScaledTensor(
            torch.empty((n, k), device="meta", dtype=torch.float8_e4m3fn),
            torch.empty((n // 128, k // 128), device="meta", dtype=torch.float32),
            format=DType.FP8_BLOCK,
        )
        model.set_submodule(name, FP8BlockLinear(weight))
    model.requires_grad_(False)
    if device.type != "meta":
        model.load_safetensors(checkpoint, device, revision=revision, strict_dtype=True)
    return model
