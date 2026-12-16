from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.models.gpt_oss.packed import PackedExperts


def _initialize_experts(
    reference: torch.nn.Module, config: GptOssConfig
) -> PackedExperts:
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    from loom.models.gpt_oss.packed import PackedExperts

    packed = PackedExperts(
        config, device=reference.get_parameter("gate_up_proj").device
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


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.detach().float(), expected.detach().float()
    return ((actual - expected).norm() / expected.norm()).item()


@pytest.mark.gpu(sm_min=90)
def test_packed_routed_expert_gradients() -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    from loom.layers import build_moe_plan
    from loom.models.gpt_oss.experts import routed_forward

    width = 96
    torch.manual_seed(31)
    cfg = GptOssConfig(hidden_size=width, intermediate_size=width, num_local_experts=6)
    with torch.device("cuda"):
        ref = GptOssExperts(cfg).to(dtype=torch.bfloat16).requires_grad_(False)
    packed = _initialize_experts(ref, cfg)
    patterns = torch.tensor([[3, 1, 0, 2], [4, 0, 2, 1], [2, 4, 1, 3]], device="cuda")
    indices = patterns[torch.arange(37, device="cuda").clamp(max=20) % 3]
    h = torch.randn(37, width, device="cuda", dtype=torch.bfloat16)
    h[0] = 0  # first row exercises clamp thresholds exactly
    h.requires_grad_()
    scores = torch.randn(
        indices.shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    grad = torch.randn_like(h)
    eager = ref(h, indices, scores)
    wanted = torch.autograd.grad(eager, (h, scores), grad)
    packed.moe_plan = build_moe_plan(
        "cuda",
        activation="clipped_swiglu",
        ordered_bf16_sum=True,
        save_preactivation=None,
    )
    actual = routed_forward(packed, h, indices, scores)
    got = torch.autograd.grad(actual, (h, scores), grad)
    assert _relative_l2(actual, eager) < 0.02
    assert _relative_l2(got[0], wanted[0]) < 0.02
    assert _relative_l2(got[1], wanted[1]) < 0.02
