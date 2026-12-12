from __future__ import annotations

from copy import deepcopy
from types import MethodType
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from loom.models.gpt_oss.packed import PackedExperts

    PackedForward = Callable[
        [PackedExperts, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ]


def _initialize_experts(reference: torch.nn.Module) -> PackedExperts:
    from transformers import GptOssConfig
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    from loom.models.gpt_oss.packed import PackedExperts

    config = GptOssConfig(
        hidden_size=reference.hidden_size,
        intermediate_size=reference.intermediate_size,
        num_local_experts=reference.num_experts,
    )
    packed = PackedExperts(config, device=reference.gate_up_proj.device)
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


def _check_packed_experts(width: int, backends: list[PackedForward]) -> None:
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    from loom.kernels.mxfp4_grouped import grouped_projection

    torch.manual_seed(31)
    cfg = GptOssConfig(hidden_size=width, intermediate_size=width, num_local_experts=6)
    with torch.device("cuda"):
        ref = GptOssExperts(cfg).to(dtype=torch.bfloat16).requires_grad_(False)
    packed = _initialize_experts(ref)
    # Leading and interior empty groups, an irregular group larger than a row tile,
    # and a final partial tile. Width 96 also exercises partial contraction/column tiles.
    counts = [0, 33, 2, 0, 65, 1]
    ends = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    rows = torch.randn(
        sum(counts), width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    y = grouped_projection(
        rows,
        ends,
        packed.gate_up_proj_blocks,
        packed.gate_up_proj_scales,
        packed.gate_up_proj_bias,
    )
    expected = torch.cat(
        [
            x @ ref.gate_up_proj[e] + ref.gate_up_proj_bias[e]
            for e, x in enumerate(rows.split(counts))
        ]
    )
    dy = torch.randn_like(y)
    (dx,) = torch.autograd.grad(y, rows, dy)
    (dx_ref,) = torch.autograd.grad(expected, rows, dy)
    assert _relative_l2(y, expected) < 0.02
    assert _relative_l2(dx, dx_ref) < 0.02
    patterns = torch.tensor([[3, 1, 0, 2], [4, 0, 2, 1], [2, 4, 1, 3]], device="cuda")
    indices = patterns[torch.arange(37, device="cuda").clamp(max=20) % 3]
    h = torch.randn(1, 37, width, device="cuda", dtype=torch.bfloat16)
    h[:, 0] = 0  # first row exercises clamp thresholds exactly
    h.requires_grad_()
    scores = torch.randn(37, 6, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(h)
    eager = ref(h, indices, scores)
    wanted = torch.autograd.grad(eager, (h, scores), grad)
    for backend in backends:
        fused = backend(packed, h, indices, scores)
        got = torch.autograd.grad(fused, (h, scores), grad)
        assert _relative_l2(fused, eager) < 0.02
        assert _relative_l2(got[0], wanted[0]) < 0.02
        assert _relative_l2(got[1], wanted[1]) < 0.02


def _check_packed_adapter_model(backend: PackedForward) -> None:
    from loom.models import build_model
    from loom.models.gpt_oss import configure_gpt_oss_training

    torch.manual_seed(39)
    reference = build_model(
        "gpt-oss-tiny", dtype=torch.bfloat16, device="cuda", lora_rank=8
    )
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith((".lora_B.weight", ".gate_B", ".up_B", ".down_B")):
                p.normal_(std=0.01)
    grouped = deepcopy(reference)
    for source, dest in zip(
        reference.backbone.layers, grouped.backbone.layers, strict=True
    ):
        bank = _initialize_experts(source.mlp.experts)
        bank.expert_lora = dest.mlp.experts.expert_lora
        bank.forward = MethodType(backend, bank)
        dest.mlp.experts = bank
    configure_gpt_oss_training(reference, attention="eager", checkpoint_layers=True)
    # Leave the synthetic packed bank's test binding in place.
    grouped.backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    ids = torch.randint(reference.vocab_size, (2, 73), device="cuda")

    def run(model: torch.nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        scores = model(ids, head_chunk_size=43)
        scores.float().mean().backward()
        return scores, {
            k: p.grad for k, p in model.named_parameters() if p.requires_grad
        }

    eager, expected = run(reference)
    fused, actual = run(grouped)
    assert _relative_l2(fused, eager) < 0.005
    for name, gradient in expected.items():
        assert _relative_l2(actual[name], gradient) < 0.05, name


def test_packed_projection_and_fused_expert_gradients() -> None:
    import pytest

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires Hopper or newer for native BF16 CUDA")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    from loom.kernels.mxfp4_moe import fused_forward, tile_fused_forward

    backends = [tile_fused_forward]
    if hasattr(torch.nn.functional, "grouped_mm"):
        backends.append(fused_forward)
    for width in (96, 2880):
        _check_packed_experts(width, backends)
    for backend in backends:
        _check_packed_adapter_model(backend)
