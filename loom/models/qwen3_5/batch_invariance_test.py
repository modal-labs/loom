"""A packed adapter's gradients must depend only on its own documents."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch

from loom import LoRAConfig, Parallelism

from .._batch_invariance import check_distributed_packing, check_packing
from .model import Qwen3_5
from .sparse import Qwen3_5Moe


def _model(
    device: torch.device, *, moe: bool = False, reserved: bool = False
) -> Qwen3_5:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

    torch.manual_seed(305)
    common: dict = dict(
        vocab_size=1024,
        pad_token_id=0,
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=1,
        linear_num_value_heads=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    if moe:
        config = Qwen3_5MoeTextConfig(
            **common,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=512,
        )
        model = Qwen3_5Moe.sparse(config, expert_range=None)
        # Checkpoint loading normally populates the empty router and expert weights.
        for block in model._moe_blocks():
            torch.nn.init.normal_(block.gate.weight, std=0.02)
            torch.nn.init.normal_(block.experts.gate_up_proj, std=0.02)
            torch.nn.init.normal_(block.experts.down_proj, std=0.02)
    else:
        model = Qwen3_5.dense(Qwen3_5TextConfig(**common, intermediate_size=1024))
    model.to(device=device, dtype=torch.bfloat16)
    configs = (
        LoRAConfig(7),
        LoRAConfig(13 if reserved else 16),
        LoRAConfig(8, train_mlp=False),
    )
    if reserved:
        from loom.adapters import set_adapter_layout

        model.max_lora_rank = 32
        model.attach_adapters((LoRAConfig(32),) * 3)
        set_adapter_layout(model, configs)
    else:
        model.attach_adapters(configs)
    # Zero-initialized B factors hide differences in both dA and dX.
    for name, param in model.named_parameters():
        if "lora_B" in name or name.endswith("_B"):
            torch.nn.init.normal_(param, std=0.02)
    return model


@pytest.mark.gpu(sm_min=90)
def test_packed_adapter_gradients() -> None:
    check_packing(Parallelism(), _model)


@pytest.mark.parametrize(
    "world",
    [
        pytest.param(n, marks=pytest.mark.gpu(count=n, dedicated=True, sm_min=90))
        for n in (2, 4)
    ],
)
def test_packed_adapter_gradients_cp(tmp_path: Path, world: int) -> None:
    layout = Parallelism(num_gpus=world, cp=world, fsdp=world)
    check_distributed_packing(tmp_path, layout, _model)


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize("cp", [2, 1])
def test_packed_adapter_gradients_ep(tmp_path: Path, cp: int) -> None:
    layout = Parallelism(num_gpus=2, cp=cp, ep=2, fsdp=2)
    check_distributed_packing(
        tmp_path, layout, partial(_model, moe=True, reserved=cp == 1)
    )


@pytest.mark.gpu(count=4, dedicated=True, sm_min=100)
def test_packed_adapter_gradients_ep_across_cp_groups(tmp_path: Path) -> None:
    layout = Parallelism(num_gpus=4, cp=2, ep=4, fsdp=4)
    check_distributed_packing(tmp_path, layout, partial(_model, moe=True))
