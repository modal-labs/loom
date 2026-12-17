"""Inkling's recurrent passes and mixed-precision experts preserve packed gradients."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from loom import LoRAConfig, Parallelism
from loom.kernels.moe.inkling_quant import InklingPackedWeight

from .._batch_invariance import check_distributed_packing, check_packing
from .checkpoint import Inkling2Config, LoopConfig
from .model import Inkling2


def _model(device: torch.device) -> Inkling2:
    torch.manual_seed(917)
    config = Inkling2Config(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=6,
        n_layers_per_attn_res_block=3,
        loop_config=LoopConfig(core_start=3, core_end=6, num_passes=2, gate_rank=64),
        intermediate_size=256,
        n_routed_experts=8,
        num_experts_per_tok=2,
        vocab_size=1024,
        unpadded_vocab_size=1024,
        sliding_window_size=128,
        rel_extent=128,
    )
    rank = dist.get_rank() if dist.is_initialized() else 0
    size = dist.get_world_size() if dist.is_initialized() else 1
    local = config.n_routed_experts // size
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            model = Inkling2(config, expert_range=(rank * local, (rank + 1) * local))
    finally:
        torch.set_default_dtype(previous)
    model.pad_token_id = 0
    rng = torch.Generator(device=device).manual_seed(175 + rank)
    for layer in model.decoder_layers():
        torch.nn.init.normal_(layer.mlp.gate.weight, std=0.02)
        bank = layer.mlp.experts
        for weight in (bank.w13_weight, bank.w2_weight):
            dense = torch.randn(weight.shape, device=device, generator=rng)
            packed = InklingPackedWeight.quantize(dense * 0.02, weight.format)
            weight.blocks.copy_(packed.values)
            weight.scales.copy_(packed.block_scales)
            if packed.expert_scales is not None:
                assert weight.expert_scales is not None
                weight.expert_scales.copy_(packed.expert_scales)
    model.attach_adapters(tuple(LoRAConfig(r, train_mlp=False) for r in (7, 16, 8)))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    return model


@pytest.mark.gpu(sm_min=100)
def test_inkling_adapter_gradients() -> None:
    check_packing(Parallelism(), _model)


@pytest.mark.gpu(count=2, dedicated=True, sm_min=100)
@pytest.mark.parametrize("cp", [2, 1])
def test_inkling_adapter_gradients_ep(tmp_path: Path, cp: int) -> None:
    layout = Parallelism(num_gpus=2, cp=cp, ep=2)
    check_distributed_packing(tmp_path, layout, _model)
