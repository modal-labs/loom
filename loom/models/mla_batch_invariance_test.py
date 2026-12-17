"""Packed multi-adapter training with native routed experts and MLA or KDA."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch

from loom import LoRAConfig, Parallelism
from loom.block_scaled_tensor import BlockScaledTensor

from ._batch_invariance import check_distributed_packing
from .deepseek_v41.checkpoint import DeepseekV41Config
from .deepseek_v41.model import DeepseekV41
from .glm5.checkpoint import PRESETS
from .glm5.model import Glm5
from .kimi_k2.checkpoint import KimiK2Config
from .kimi_k2.model import KimiK2
from .kimi_k3.checkpoint import KimiConfig
from .kimi_k3.model import KimiK3
from .moe import RoutedModel


def _decoder(name: str) -> Glm5 | DeepseekV41 | KimiK2 | KimiK3:
    # Retain each kernel's head dimensions, while reducing hidden and expert widths.
    if name == "deepseek":
        return DeepseekV41(
            DeepseekV41Config(
                vocab_size=1024,
                hidden_size=512,
                q_lora_rank=128,
                o_lora_rank=128,
                num_hidden_layers=1,
                n_routed_experts=8,
                num_experts_per_tok=2,
                moe_intermediate_size=256,
                engram_layer_ids=(),
                compress_ratios=(2,),
                kv_source_layer_ids=(0,),
                index_source_layer_ids=(0,),
            )
        )
    if name == "kimi-k3":
        return KimiK3(
            KimiConfig(
                vocab_size=1024,
                pad_token_id=0,
                hidden_size=512,
                q_lora_rank=128,
                num_hidden_layers=2,
                num_attention_heads=8,
                intermediate_size=512,
                routed_expert_hidden_size=512,
                moe_intermediate_size=256,
                num_experts=8,
                num_experts_per_token=2,
                index_topk=0,
                mla_layers=(1,),
            )
        )
    if name == "kimi-k2":
        return KimiK2(
            KimiK2Config(
                vocab_size=1024,
                pad_token_id=0,
                hidden_size=512,
                q_lora_rank=128,
                num_hidden_layers=1,
                num_attention_heads=8,
                first_k_dense_replace=0,
                n_routed_experts=8,
                num_experts_per_tok=2,
                moe_intermediate_size=256,
            )
        )
    config = PRESETS[name].config()
    return Glm5(
        replace(
            config,
            vocab_size=1024,
            pad_token_id=0,
            hidden_size=512,
            q_lora_rank=128,
            num_hidden_layers=1,
            first_k_dense_replace=0,
            n_routed_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
        )
    )


def _model(device: torch.device, *, name: str) -> RoutedModel:
    torch.manual_seed(842)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            model = _decoder(name)
    finally:
        torch.set_default_dtype(previous)
    # Populate normally checkpoint-backed tensors, including finite native
    # FP4 blocks with nonzero scales and explicit FP32 expert logits.
    model.requires_grad_(False)
    for key, p in model.named_parameters():
        if isinstance(p, BlockScaledTensor):
            p.blocks.random_(0, 256)
            if p.expert_scales is not None:
                p.scales.fill_(0.5)
                p.expert_scales.fill_(0.02)
            else:
                p.scales.fill_(120)
        elif "norm" not in key:
            torch.nn.init.normal_(p, std=0.02)
    model.attach_adapters(
        (LoRAConfig(7), LoRAConfig(16), LoRAConfig(8, train_mlp=False))
    )
    for key, p in model.named_parameters():
        if "lora_B" in key or key.endswith("_B"):
            torch.nn.init.normal_(p, std=0.02)
    return model


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize(
    "name", ["kimi-k2", "kimi-k3", "glm-5.3", "glm-5.3-flash", "deepseek"]
)
def test_mla_packed_adapter_gradients(tmp_path: Path, name: str) -> None:
    layout = Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2)
    check_distributed_packing(tmp_path, layout, partial(_model, name=name))


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_independent_fp4_expert_sources(tmp_path: Path) -> None:
    # The two expert peers serve different document counts and pack sizes.
    layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
    check_distributed_packing(tmp_path, layout, partial(_model, name="kimi-k2"))
