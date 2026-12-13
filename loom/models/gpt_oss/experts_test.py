from __future__ import annotations

from copy import deepcopy
from typing import TypedDict
from unittest.mock import Mock, patch

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.layers import build_moe_plan
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.models.gpt_oss.experts import grouped_forward
from loom.numerics import DType
from loom.parallelism import ExpertParallel
from loom.train import ActivationCheckpointing


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    actual, expected = actual.detach().float(), expected.detach().float()
    return {
        "relative_l2": ((actual - expected).norm() / expected.norm()).item(),
        "max_abs": (actual - expected).abs().max().item(),
    }


class _ExpertErrors(TypedDict):
    expert_rows: list[int]
    output: dict[str, float]
    hidden_gradient: dict[str, float]
    routing_score_gradient: dict[str, float]


class _AdapterErrors(TypedDict):
    logprobs: dict[str, float]
    adapter_gradients: dict[str, dict[str, float]]


def compare_expert_bank(
    device: torch.device | str, dtype: torch.dtype, width: int
) -> _ExpertErrors:
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    torch.manual_seed(19)
    config = GptOssConfig(
        hidden_size=width, intermediate_size=width, num_local_experts=6
    )
    with torch.device(device):
        experts = GptOssExperts(config).to(dtype=dtype)
    experts.requires_grad_(False)
    for weight in experts.parameters():
        weight.normal_(std=width**-0.5)
    experts.gate_up_proj_bias[:, :4] = torch.tensor(
        [8, -9, -8, 9], device=device, dtype=dtype
    )
    patterns = torch.tensor([[3, 1, 0, 2], [4, 0, 2, 1], [2, 4, 1, 3]], device=device)
    routes = patterns[torch.arange(37, device=device).clamp(max=20) % 3]
    x = torch.randn(37, width, device=device, dtype=dtype, requires_grad=True)
    scores = torch.randn(routes.shape, device=device, dtype=dtype, requires_grad=True)
    grad = torch.randn_like(x)
    expected = experts(x, routes, scores)
    wanted = torch.autograd.grad(expected, (x, scores), grad)
    actual = grouped_forward(experts, x, routes, scores)
    observed = torch.autograd.grad(actual, (x, scores), grad)
    return {
        "expert_rows": torch.bincount(routes.flatten(), minlength=6).tolist(),
        "output": relative_error(actual, expected),
        "hidden_gradient": relative_error(observed[0], wanted[0]),
        "routing_score_gradient": relative_error(observed[1], wanted[1]),
    }


def compare_adapter_model(backend: str = "grouped", rank: int = 8) -> _AdapterErrors:
    torch.manual_seed(29)
    base = build_test_gpt_oss(device="cuda", dtype=torch.bfloat16, lora_rank=rank)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if name.endswith((".lora_B.weight", ".gate_B", ".up_B", ".down_B")):
                p.normal_(std=0.01)
    grouped = deepcopy(base)
    configure_gpt_oss_training(grouped, attention="eager", experts=backend)
    configure_gpt_oss_training(
        base, attention="eager", activation_checkpointing=ActivationCheckpointing.LAYER
    )
    assert all(
        bank.save_preactivation == DType.MXFP8 for bank in grouped.expert_banks()
    )
    assert grouped.state_dict().keys() == base.state_dict().keys()
    ids = torch.randint(base.vocab_size, (2, 73), device="cuda")

    def evaluate(
        model: torch.nn.Module,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        vals = model(ids, head_chunk_size=43)
        vals.float().mean().backward()
        gradients = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, name
                gradients[name] = p.grad
        return vals, gradients

    expected, wanted = evaluate(base)
    actual, observed = evaluate(grouped)
    assert observed.keys() == wanted.keys()
    return {
        "logprobs": relative_error(actual, expected),
        "adapter_gradients": {
            k: relative_error(observed[k], wanted[k]) for k in wanted
        },
    }


def test_grouped_dispatch_matches_eager_with_empty_and_uneven_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")

    # Test routing and autograd independently of a CUDA-specific grouped kernel.
    def grouped_mm(
        x: torch.Tensor, w: torch.Tensor, *, offs: torch.Tensor
    ) -> torch.Tensor:
        chunks = x.tensor_split(offs[:-1].tolist())
        return torch.cat(
            [rows @ matrix for rows, matrix in zip(chunks, w, strict=True)]
        )

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", grouped_mm, raising=False)
    errors = compare_expert_bank("cpu", torch.float32, 64)
    assert errors["expert_rows"][-1] == 0
    for k in ("output", "hidden_gradient", "routing_score_gradient"):
        assert errors[k]["relative_l2"] < 1e-5


@pytest.mark.gpu
def test_native_grouped_bf16_cuda() -> None:
    if not hasattr(torch.nn.functional, "grouped_mm"):
        pytest.skip("requires torch.nn.functional.grouped_mm")
    pytest.importorskip("transformers")
    bank = compare_expert_bank("cuda", torch.bfloat16, 2880)
    for k in ("output", "hidden_gradient", "routing_score_gradient"):
        assert bank[k]["relative_l2"] < 0.02
    model = compare_adapter_model()
    assert model["logprobs"]["relative_l2"] < 0.005
    assert max(x["relative_l2"] for x in model["adapter_gradients"].values()) < 0.05


@pytest.mark.gpu(sm=(100, 103))
def test_cute_gpt_oss_model_forward_backward() -> None:
    pytest.importorskip("quack")
    pytest.importorskip("transformers")
    # Full training checks both checkpoint-native base matrices and the two
    # trainable expert biases. Rank 8 additionally checks all six LoRA factors.
    for rank in (0, 8):
        model = compare_adapter_model("cute", rank=rank)
        assert model["logprobs"]["relative_l2"] < 0.005
        for name, diff in model["adapter_gradients"].items():
            assert diff["relative_l2"] < 0.06, (name, diff)


def test_routed_rejects_expert_factor_override_before_kernel_launch() -> None:
    from loom.models.gpt_oss.experts import routed_forward

    pytest.importorskip("transformers")
    model = build_test_gpt_oss(
        dtype=torch.bfloat16,
        lora_rank=8,
        numerics={"*experts.gate_proj.lora_B.weight": {"forward": "fp32"}},
    )
    bank = model.backbone.layers[0].mlp.experts
    bank.moe_plan = build_moe_plan("cpu")
    with pytest.raises(ValueError, match="BF16 operand compute"):
        routed_forward(
            bank,
            torch.empty(1, 64),
            torch.empty(1, 2, dtype=torch.int64),
            torch.empty(1, 2),
        )


def test_growing_peer_workspace_preserves_activation_replay() -> None:
    model = build_test_gpt_oss(lora_rank=5)
    bank = model.backbone.layers[0].mlp.experts
    model.expert_parallel = ExpertParallel(Mock(), None)
    model.ep_backend = "peer"
    bank.save_preactivation = DType.MXFP8
    first, second = Mock(), Mock()
    with patch(
        "loom.models.gpt_oss.experts.build_moe_plan", side_effect=[first, second]
    ) as build_plan:
        model.reserve_peer_workspace(128)
        model.reserve_peer_workspace(256)
    assert [
        call.kwargs["save_preactivation"] for call in build_plan.call_args_list
    ] == [DType.MXFP8] * 2
    for call in build_plan.call_args_list:
        assert call.kwargs["backend"] == "auto"
        assert call.kwargs["peer"].compute == DType.BF16
    first.close.assert_called_once()
    assert all(layer.mlp.experts.moe_plan is second for layer in model.backbone.layers)
    model.close_expert_parallel()
    second.close.assert_called_once()
