"""Dense Qwen3 LoRA invariance under repacking, including tied embeddings."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch

from loom import LoRAConfig, Parallelism

from .._batch_invariance import check_distributed_packing, check_packing
from .model import Qwen3


def _model(device: torch.device, *, fp8: bool = False) -> Qwen3:
    from transformers import Qwen3Config

    torch.manual_seed(303)
    config = Qwen3Config(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2 if fp8 else 1,
        num_hidden_layers=2,
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = Qwen3(config, device=device, dtype=torch.bfloat16)
    if fp8:
        from loom.block_scaled_tensor import BlockScaledTensor
        from loom.layers.linear import FP8BlockLinear
        from loom.numerics import DType

        config.quantization_config = {"quant_method": "fp8"}
        for name, layer in tuple(model.named_modules()):
            if not name.endswith("_proj") or not isinstance(layer, torch.nn.Linear):
                continue
            weight = layer.weight.detach()
            n, k = weight.shape
            scaled = BlockScaledTensor(
                (weight * 128).to(torch.float8_e4m3fn),
                torch.full((n // 128, k // 128), 1 / 128, device=device),
                format=DType.FP8_BLOCK,
            )
            model.set_submodule(name, FP8BlockLinear(scaled))
    model.attach_adapters(
        (LoRAConfig(7), LoRAConfig(16), LoRAConfig(8, train_mlp=False))
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    return model


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("fp8", [False, True])
def test_packed_adapter_gradients(fp8: bool) -> None:
    check_packing(Parallelism(), partial(_model, fp8=fp8))


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize("fp8", [False, True])
def test_packed_adapter_gradients_cp(tmp_path: Path, fp8: bool) -> None:
    layout = Parallelism(num_gpus=2, cp=2, fsdp=2)
    check_distributed_packing(tmp_path, layout, partial(_model, fp8=fp8))
