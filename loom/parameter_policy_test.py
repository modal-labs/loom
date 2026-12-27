from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import GptOssConfig

from loom.layers import LoRALinear
from loom.layers.host_embedding import MXFP8Embedding
from loom.models.gpt_oss.experts import make_experts
from loom.numerics import DType, ParameterNumerics
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_fsdp_transport, configure_parameter_numerics


def adapted_layer() -> LoRALinear:
    base = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    return LoRALinear(base, 2)


def test_fsdp_wire_formats_follow_storage_and_gradient() -> None:
    model = adapted_layer()
    policies = configure_parameter_numerics(
        model, parallelism=Parallelism(num_gpus=2, fsdp=2)
    )
    base, adapter = policies["weight"], policies["lora_A.weight"]
    assert base.forward_all_gather == DType.BF16
    assert base.gradient_reduce_scatter is base.gradient_all_reduce is None
    assert adapter.forward_all_gather == adapter.gradient_reduce_scatter == DType.FP32
    assert adapter.gradient_all_reduce is None
    hybrid = configure_parameter_numerics(
        model, parallelism=Parallelism(num_gpus=4, fsdp=2, cp=2)
    )
    assert hybrid["lora_A.weight"].gradient_all_reduce == DType.FP32


@pytest.mark.parametrize("format", [DType.BF16, DType.MXFP8])
def test_only_gradient_transport_can_be_overridden(format: DType) -> None:
    model = adapted_layer()
    layout = Parallelism(num_gpus=4, fsdp=2)
    native = configure_parameter_numerics(model, parallelism=layout)
    scatter = configure_fsdp_transport(model, layout, reduce_scatter=f"{format}_a2a")
    assert scatter["weight"] == native["weight"]
    assert scatter["lora_A.weight"].forward_all_gather == DType.FP32
    assert scatter["lora_A.weight"].gradient_reduce_scatter == format
    assert scatter["lora_A.weight"].gradient_all_reduce == DType.FP32
    assert configure_parameter_numerics(model) == scatter
    assert configure_fsdp_transport(model, layout) == native
    assert configure_parameter_numerics(model, parallelism=layout) == native

    # Multi-adapter trainables use a local active-mask reduction, even under FSDP.
    model = LoRALinear(
        nn.Linear(4, 3, bias=False).requires_grad_(False), 2, num_adapters=2
    )
    with pytest.raises(ValueError, match="no sharded .*gradients"):
        configure_fsdp_transport(model, layout, reduce_scatter=f"{format}_a2a")


def test_host_embedding_has_one_policy_and_no_collectives() -> None:
    model = MXFP8Embedding(19, 128)
    setattr(model, "host_parameter_names", ("weight", "scale"))
    for fsdp in (1, 2):
        policy = configure_fsdp_transport(model, Parallelism(num_gpus=2, fsdp=fsdp))
        assert policy == {
            "weight": ParameterNumerics(storage=DType.MXFP8, master=None, gradient=None)
        }


def test_discover_packed_and_trainable_storage() -> None:
    model = nn.Module()
    model.mlp = mlp = nn.Module()
    bank = make_experts(
        GptOssConfig(num_local_experts=2, hidden_size=32, intermediate_size=32),
        packed=True,
    )
    mlp.experts = bank
    bank.attach_lora((2,))
    model.q_proj = adapted_layer()
    model.low_precision = nn.Parameter(torch.ones(3, dtype=torch.float16))
    model.register_buffer("position_ids", torch.arange(3))
    policies = configure_parameter_numerics(model, parallelism=Parallelism(num_gpus=2))

    assert len(policies) == len(list(model.parameters()))
    assert "position_ids" not in policies
    assert not any(
        "expert_lora." in k or "_blocks" in k or "_scales" in k for k in policies
    )
    packed = policies["mlp.experts.down_proj"]
    assert policies["mlp.experts.gate_up_proj"] == packed
    assert (
        packed.storage == DType.MXFP4
        and packed.forward == packed.backward == DType.BF16
    )
    assert packed.gradient is packed.gradient_all_reduce is packed.master is None
    for projection in ("gate_proj", "up_proj", "down_proj"):
        for factor in ("A", "B"):
            policy = policies[f"mlp.experts.{projection}.lora_{factor}.weight"]
            assert policy == policies[f"q_proj.lora_{factor}.weight"]
            assert (
                policy.storage
                == policy.master
                == policy.gradient
                == policy.gradient_all_reduce
                == DType.FP32
            )
            assert policy.forward == policy.backward == DType.BF16
    low_precision = policies["low_precision"]
    assert low_precision.master == DType.FP32
    assert (
        low_precision.forward
        == low_precision.storage
        == low_precision.gradient
        == low_precision.gradient_all_reduce
        == DType.FP16
    )

    name = "mlp.experts.gate_proj.lora_B.weight"
    layout = Parallelism(num_gpus=2, fsdp=2)
    sharded = configure_parameter_numerics(model, parallelism=layout)
    assert sharded["mlp.experts.down_proj"].forward_all_gather == DType.MXFP4
    assert sharded[name].forward_all_gather == sharded[name].storage == DType.FP32
    assert sharded[name].forward == sharded[name].backward == DType.BF16
    bank.forward_dtype = DType.MXFP4
    native = configure_parameter_numerics(model, parallelism=layout)[
        "mlp.experts.down_proj"
    ]
    assert native.forward == native.storage == native.forward_all_gather == DType.MXFP4
    assert native.backward == DType.MXFP8


def test_tied_aliases_report_the_same_gradient_transport() -> None:
    model = nn.Module()
    model.first = model.other = adapted_layer()
    layout = Parallelism(num_gpus=2, fsdp=2)
    policies = configure_fsdp_transport(model, layout, reduce_scatter="mxfp8_a2a")
    first = policies["first.lora_A.weight"]
    assert first == policies["other.lora_A.weight"]
    assert first.gradient_reduce_scatter == DType.MXFP8
    assert first.forward == first.backward == DType.BF16
    assert configure_parameter_numerics(model) == policies


def test_provider_can_declare_fp32_compute_with_bf16_storage() -> None:
    model = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    setattr(model, "weight_operand_dtypes", {"weight": torch.float32})
    policy = configure_parameter_numerics(model)["weight"]
    assert policy.storage == DType.BF16
    assert policy.gradient == DType.FP32
    assert policy.master == DType.FP32
    assert policy.forward == policy.backward == DType.FP32
