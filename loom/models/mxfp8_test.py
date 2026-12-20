from __future__ import annotations

import pytest
import torch

from loom.models import build_model
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import TrainingConfig

from .mxfp8 import configure_mxfp8_training


def test_training_precision_is_independent_of_storage_and_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_model(
        "qwen3.5-35b-a3b",
        device="meta",
        dtype=torch.bfloat16,
        weights="pretrained",
        lora_rank=0,
    )
    assert isinstance(model, Qwen3_5Moe)
    original = dict(model.named_parameters())
    with pytest.raises(ValueError, match="Blackwell"):
        configure_mxfp8_training(model, enabled=True)
    monkeypatch.setattr("loom.models.mxfp8.training_gpu_family", lambda _: "blackwell")
    configure_mxfp8_training(model, enabled=True)
    assert dict(model.named_parameters()) == original
    assert all(bank.training_grad_key is not None for bank in model.expert_banks())
    layout = Parallelism(num_gpus=4, fsdp=2)
    policies = configure_parameter_numerics(model, parallelism=layout)
    prefix = "model.language_model.layers.0."
    for name in (
        "linear_attn.in_proj_qkv.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ):
        policy = policies[prefix + name]
        assert policy.storage == policy.gradient == DType.BF16
        assert policy.forward_all_gather == DType.BF16
        assert policy.gradient_reduce_scatter == DType.FP32
        assert policy.gradient_all_reduce is None
        assert policy.forward == policy.backward == DType.MXFP8
    for name in (
        "lm_head.weight",
        prefix + "mlp.gate.weight",
        prefix + "linear_attn.in_proj_a.weight",
    ):
        assert policies[name].forward == DType.BF16
    configure_mxfp8_training(model, enabled=False)
    assert all(
        p.forward != DType.MXFP8 for p in configure_parameter_numerics(model).values()
    )


def test_mxfp8_requires_full_training() -> None:
    model = build_model("qwen3.5-4b", device="meta", weights="pretrained", lora_rank=8)
    with pytest.raises(ValueError, match="without LoRA"):
        configure_mxfp8_training(model, enabled=True)
    with pytest.raises(ValueError, match="training_precision"):
        TrainingConfig(training_precision=DType.NVFP4)
