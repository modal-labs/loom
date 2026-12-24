from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest
import torch

from loom._testing import build_test_gpt_oss, small_gpt_oss_config
from loom.layers import build_moe_plan
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.models.gpt_oss.experts import make_experts
from loom.numerics import DType
from loom.parallelism import ExpertParallel
from loom.train import ActivationCheckpointing

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.models.moe import ExpertBank


def _assert_relative(
    actual: torch.Tensor, expected: torch.Tensor, tol: float, label: str
) -> None:
    actual, expected = actual.detach().float(), expected.detach().float()
    error = (actual - expected).norm() / expected.norm()
    assert error.item() < tol, (label, error.item())


def _packed_experts(reference: torch.nn.Module, config: GptOssConfig) -> ExpertBank:
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    packed = make_experts(
        config, packed=True, device=reference.get_parameter("gate_up_proj").device
    )
    for proj in ("gate_up_proj", "down_proj"):
        blocks = getattr(packed, proj + "_blocks").random_(256)
        scales = getattr(packed, proj + "_scales").random_(118, 124)
        bias = getattr(packed, proj + "_bias").normal_(std=0.025)
        if proj == "gate_up_proj":
            bias[:, :8] = bias.new_tensor(
                [7, -7, 6.96875, 7.03125, 7.03125, -6.96875, -7.03125, 7]
            )
        # HF's independent LUT / ldexp implementation, in original [E, in, out] order.
        getattr(reference, proj).copy_(
            convert_moe_packed_tensors(blocks, scales, rows_per_chunk=32768)
        )
        getattr(reference, proj + "_bias").copy_(bias)
    return packed


@pytest.mark.parametrize(
    "device,width,packed",
    [
        pytest.param("cpu", 64, False, id="fp32"),
        pytest.param("cuda", 2880, False, marks=pytest.mark.gpu(sm_min=90), id="bf16"),
        pytest.param("cuda", 96, True, marks=pytest.mark.gpu(sm_min=90), id="mxfp4"),
    ],
)
def test_routed_dispatch_matches_eager_with_empty_and_uneven_experts(
    device: str, width: int, packed: bool
) -> None:
    if packed:
        pytest.importorskip("triton")
    elif device == "cuda" and not hasattr(torch.nn.functional, "grouped_mm"):
        pytest.skip("requires torch.nn.functional.grouped_mm")
    pytest.importorskip("transformers")
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    torch.manual_seed(31 if packed else 19)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    config = GptOssConfig(
        hidden_size=width, intermediate_size=width, num_local_experts=6
    )
    with torch.device(device):
        experts = GptOssExperts(config).to(dtype=dtype).requires_grad_(False)
    if packed:
        bank = _packed_experts(experts, config)
    else:
        for weight in experts.parameters():
            weight.normal_(std=width**-0.5)
        experts.gate_up_proj_bias[:, :4] = torch.tensor(
            [8, -9, -8, 9], device=device, dtype=dtype
        )
    patterns = torch.tensor([[3, 1, 0, 2], [4, 0, 2, 1], [2, 4, 1, 3]], device=device)
    routes = patterns[torch.arange(37, device=device).clamp(max=20) % 3]
    assert not (routes == 5).any()
    x = torch.randn(37, width, device=device, dtype=dtype)
    if packed:
        x[0] = 0  # Exercise the clamp thresholds exactly.
    x.requires_grad_()
    scores = torch.randn(routes.shape, device=device, dtype=dtype, requires_grad=True)
    grad = torch.randn_like(x)
    if not packed:
        bank = make_experts(config, dtype, device=device).requires_grad_(False)
        state = experts.state_dict()
        for name in ("gate_up_proj", "down_proj"):
            state[name] = state[name].mT
        bank.load_state_dict(state)
    bank.moe_plan = build_moe_plan(
        device, activation="clipped_swiglu", save_preactivation=None
    )

    def run(model: torch.nn.Module) -> tuple[torch.Tensor, ...]:
        out = model(x, routes, scores)
        return out, *torch.autograd.grad(out, (x, scores), grad)

    expected = run(experts)
    for label, actual, ref in zip(
        ("output", "hidden", "scores"), run(bank), expected, strict=True
    ):
        _assert_relative(actual, ref, 1e-5 if device == "cpu" else 0.02, label)


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("rank", (0, 8), ids=["full", "lora"])
def test_gpt_oss_model_forward_backward(rank: int) -> None:
    pytest.importorskip("quack")
    pytest.importorskip("transformers")
    # Full training checks both base matrices and biases. LoRA covers all six factors.
    torch.manual_seed(29)
    base = build_test_gpt_oss(device="cuda", dtype=torch.bfloat16, lora_rank=rank)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if name.endswith((".lora_B.weight", ".gate_B", ".up_B", ".down_A")):
                p.normal_(std=0.01)
    # Exercise sparse top-k in layer 0. In layer 1 a BF16 near-tie can
    # change expert membership after the two different layer-0 GEMMs.
    # Keep its softmax differentiable over a common set for gradient parity.
    router = base.decoder_layers()[-1].mlp.router
    router.top_k = router.num_experts
    routed = deepcopy(base)
    configure_gpt_oss_training(routed)
    expected_backend = (
        "cute" if torch.cuda.get_device_capability()[0] == 10 else "torch"
    )
    assert (
        routed.expert_precision(pretrained=False)["projection_backend"]
        == expected_backend
    )
    assert all(
        bank.moe_plan is not None and bank.moe_plan.save_preactivation == DType.MXFP8
        for bank in routed.expert_banks()
    )
    base.checkpointing = ActivationCheckpointing.LAYER
    assert routed.state_dict().keys() == base.state_dict().keys()
    ids = torch.randint(base.vocab_size, (2, 73), device="cuda")

    expected = base(ids, head_chunk_size=43)
    expected.float().mean().backward()
    actual = routed(ids, head_chunk_size=43)
    actual.float().mean().backward()
    _assert_relative(actual, expected, 0.005, "logprobs")
    for name, parameter in base.named_parameters():
        other = routed.get_parameter(name)
        assert other.requires_grad == parameter.requires_grad, name
        if parameter.requires_grad:
            assert parameter.grad is not None and other.grad is not None, name
            _assert_relative(other.grad, parameter.grad, 0.06, name)


@pytest.mark.parametrize("field", ["swiglu_alpha", "swiglu_limit"])
def test_reject_unsupported_clipped_swiglu(field: str) -> None:
    config = small_gpt_oss_config()
    setattr(config, field, 2.0)
    with pytest.raises(ValueError, match="alpha=1.702 and limit=7"):
        make_experts(config)


def test_lazy_peer_workspace_preserves_activation_replay_on_growth() -> None:
    model = build_test_gpt_oss(lora_rank=5)
    bank = model.backbone.layers[0].mlp.experts
    model._save_preactivation = DType.MXFP8
    group = Mock()
    group.size.return_value = 2
    group.rank.return_value = 0
    first, second = Mock(), Mock()
    with patch(
        "loom.models.moe.build_moe_plan", side_effect=[first, second]
    ) as build_plan:
        model.configure_expert_parallel(ExpertParallel(group, None))
        build_plan.assert_not_called()
        assert bank.moe_plan is None
        with pytest.raises(RuntimeError, match="reserve the peer workspace"):
            model.forward_hidden(torch.zeros((1, 4), dtype=torch.long))
        model.reserve_peer_workspace(128)
        model.reserve_peer_workspace(256)
    assert [
        call.kwargs["save_preactivation"] for call in build_plan.call_args_list
    ] == [DType.MXFP8] * 2
    for call in build_plan.call_args_list:
        assert call.kwargs["group"] is group
        assert call.kwargs["backend"] == "auto"
        assert call.kwargs["peer"].compute == DType.BF16
    first.close.assert_called_once()
    assert all(layer.mlp.experts.moe_plan is second for layer in model.backbone.layers)
    model.close_expert_parallel()
    second.close.assert_called_once()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_router_matches_stock_at_bf16_topk_boundary(device: str) -> None:
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter

    from .experts import Router

    config = small_gpt_oss_config()
    router = Router(config, torch.bfloat16).to(device)
    reference = GptOssTopKRouter(config).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        router.weight.zero_()
        router.weight[:, :4].copy_(torch.eye(4))
        router.bias.zero_()
    reference.load_state_dict(router.state_dict())
    x = torch.zeros(
        3, config.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    with torch.no_grad():
        x[:, :4] = x.new_tensor(
            [
                [0.0938, -0.0074, 0.0425, 0.0420],
                [0.0938, -0.0070, 0.0417, 0.0435],
                [0.0938, -0.0070, 0.0420, 0.0420],
            ]
        )
    actual = router(x)
    expected = reference(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual[1][:, 0].sum().backward()
    expected[1][:, 0].sum().backward()
    torch.testing.assert_close(
        router.weight.grad, reference.weight.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(router.bias.grad, reference.bias.grad, rtol=0, atol=0)
