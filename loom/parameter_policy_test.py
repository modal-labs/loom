from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from loom.layers import Linear, LoRALinear
from loom.models.gpt_oss.experts import attach_expert_lora
from loom.models.gpt_oss.packed import PackedExperts
from loom.numerics import DType, ParameterNumerics
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics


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


def test_discover_packed_and_trainable_storage() -> None:
    model = nn.Module()
    model.mlp = nn.Module()
    bank = PackedExperts(
        SimpleNamespace(num_local_experts=2, hidden_size=32, intermediate_size=32)
    )
    model.mlp.experts = bank
    attach_expert_lora(bank, 2)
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
    assert low_precision.master is None
    assert (
        low_precision.forward
        == low_precision.storage
        == low_precision.gradient_all_reduce
        == DType.FP16
    )

    rules = {"mlp.experts.gate_proj.lora_B.weight": {"forward": "fp32"}}
    policies = configure_parameter_numerics(model, rules)
    assert bank.expert_lora.compute_dtypes == {"gate_B": torch.float32}
    assert policies["mlp.experts.gate_proj.lora_B.weight"].backward == DType.FP32
    assert configure_parameter_numerics(model) == policies

    layout = Parallelism(num_gpus=2, fsdp=2)
    sharded = configure_parameter_numerics(model, parallelism=layout)
    assert sharded["mlp.experts.down_proj"].forward_all_gather == DType.MXFP4
    bank.forward_dtype = DType.MXFP4
    native = configure_parameter_numerics(model, parallelism=layout)[
        "mlp.experts.down_proj"
    ]
    assert native.forward == native.storage == native.forward_all_gather == DType.MXFP4
    assert native.backward == DType.MXFP8


def test_apply_glob_and_full_policy_executes_declared_arithmetic() -> None:
    model = adapted_layer()
    with torch.no_grad():
        model.lora_B.weight.normal_()
    config = ParameterNumerics(forward=DType.FP32, backward=DType.FP32)
    policies = configure_parameter_numerics(model, {"lora_?.weight": config})
    assert set(policies) == set(dict(model.named_parameters()))
    assert policies["weight"].forward == DType.BF16
    assert model.compute_dtypes == {"lora_A": torch.float32, "lora_B": torch.float32}
    assert configure_parameter_numerics(model) == policies
    x = torch.randn(7, 4, dtype=torch.bfloat16, requires_grad=True)
    actual = model(x)
    expected = F.linear(x, model.weight) + F.linear(
        F.linear(x.float(), model.lora_A.weight), model.lora_B.weight
    ).to(x.dtype)
    gradient = torch.randn_like(actual)
    leaves = (x, model.lora_A.weight, model.lora_B.weight)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual, leaves, gradient),
        torch.autograd.grad(expected, leaves, gradient),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ({"no.such.*": {"forward": "bf16"}}, "matched no weights"),
        ({"lora_*.weight": {"forward": "bf16"}}, "overlapping"),
        ({"lora_B.weight": {"unknown": "bf16"}}, "unknown parameter numerics"),
        ({"lora_B.weight": {"forward_all_gather": "bf16"}}, "forward_all_gather"),
        ({"lora_B.weight": {"gradient_all_reduce": "fp16"}}, "gradient_all_reduce"),
        ({"lora_B.weight": {"forward": "mxfp4"}}, "operand compute"),
        ({"lora_B.weight": {"storage": "bf16"}}, "storage"),
        ({"lora_B.weight": {"backward": "fp32"}}, "equal forward and backward"),
        ({"weight": {"gradient": "fp32"}}, "gradient"),
    ],
)
def test_validate_all_before_mutating(
    invalid: dict[str, dict[str, str]], message: str
) -> None:
    model = adapted_layer()
    rules = {"lora_A.weight": {"forward": "fp32"}, **invalid}
    with pytest.raises(ValueError, match=message):
        configure_parameter_numerics(model, rules)
    assert model.compute_dtypes == {}


def test_tied_aliases_share_rules_and_report_names() -> None:
    model = nn.Module()
    model.first = adapted_layer()
    model.other = model.first
    rules = {"first.lora_A.weight": {"forward": "fp32"}}
    policies = configure_parameter_numerics(model, rules)
    assert policies["first.lora_A.weight"] == policies["other.lora_A.weight"]
    assert policies["other.lora_A.weight"].forward == DType.FP32
    serialized = {k: p.to_dict() for k, p in policies.items()}
    assert configure_parameter_numerics(model, serialized) == policies
    with pytest.raises(ValueError, match="conflicting numerical rules on tied weight"):
        configure_parameter_numerics(
            model, {**rules, "other.lora_A.weight": {"forward": "fp16"}}
        )
    assert model.first.compute_dtypes["lora_A"] == torch.float32


def test_native_linear_fp32_master_bf16_compute() -> None:
    model = nn.Module()
    model.proj = Linear(4, 3, bias=False)
    model.frozen = adapted_layer()
    model.biased = Linear(3, 3, bias=True)
    policies = configure_parameter_numerics(
        model,
        {"proj.weight": {"forward": "bf16"}, "frozen.weight": {"forward": "fp32"}},
        parallelism=Parallelism(num_gpus=2),
    )
    assert policies["proj.weight"] == ParameterNumerics(gradient_all_reduce=DType.FP32)
    assert model.proj.compute_dtypes["weight"] == torch.bfloat16
    assert model.frozen.compute_dtypes["weight"] == torch.float32
    assert policies["frozen.weight"].master is None
    assert policies["frozen.weight"].storage == DType.BF16
    assert policies["frozen.lora_A.weight"].forward == DType.BF16
    assert (
        configure_parameter_numerics(model, parallelism=Parallelism(num_gpus=2))
        == policies
    )
    with pytest.raises(ValueError, match="biased.weight: forward"):
        configure_parameter_numerics(model, {"biased.weight": {"forward": "bf16"}})


def test_deepseek_router_declares_fp32_compute_with_bf16_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")
    from loom.models import build_model

    model = build_model("deepseek-v3-tiny", dtype=torch.bfloat16, lora_rank=0)
    policies = configure_parameter_numerics(model)
    name = "model.layers.1.mlp.gate.weight"
    assert policies[name].storage == policies[name].gradient == DType.BF16
    assert policies[name].forward == policies[name].backward == DType.FP32
    gate = model.get_submodule(name.removesuffix(".weight"))
    linear = F.linear
    operands = []

    def observe(
        x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        operands.append((x.dtype, w.dtype))
        return linear(x, w, bias)

    monkeypatch.setattr(F, "linear", observe)
    gate(torch.randn(3, gate.weight.shape[1], dtype=torch.bfloat16))
    assert operands == [(torch.float32, torch.float32)]
    with pytest.raises(ValueError, match="forward=bf16 is unsupported"):
        configure_parameter_numerics(model, {name: {"forward": "bf16"}})
