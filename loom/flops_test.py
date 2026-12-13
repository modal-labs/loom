from collections.abc import Sequence

import pytest
import torch

from loom.flops import FlopCount, estimate_model_flops
from loom.models import build_model


def visible_pairs(lengths: Sequence[int], window: int | None = None) -> int:
    return sum(
        1
        for length in lengths
        for q in range(length)
        for k in range(q + 1)
        if window is None or q - k < window
    )


def test_gpt_oss_gqa_window_and_active_experts() -> None:
    model = build_model("gpt-oss-20b", device="meta")
    blocks, width, q_heads, kv_heads, head = 24, 2880, 64, 8, 64
    experts, top_k, ff, vocab = 32, 4, 2880, 201088
    lengths = [132, 3]  # Includes a partial sliding window and a saturated one.
    rows = sum(lengths)
    q, kv = q_heads * head, kv_heads * head
    projections = width * (q + kv + kv) + q * width
    router = width * experts
    active_experts = top_k * (width * 2 * ff + ff * width)
    head_linear = (rows - len(lengths)) * width * vocab
    linear = 2 * (rows * blocks * (projections + router + active_experts) + head_linear)
    attention = (
        4 * q * (blocks // 2) * (visible_pairs(lengths, 128) + visible_pairs(lengths))
    )
    assert estimate_model_flops(model, lengths) == FlopCount(
        linear + attention, linear + 2 * attention, linear
    )


def test_custom_provider_can_supply_or_omit_estimate() -> None:
    model = torch.nn.Embedding(9, 9)
    assert estimate_model_flops(model, [3]) is None
    setattr(model, "estimate_flops", lambda lengths: FlopCount(sum(lengths), 0, 0))
    assert estimate_model_flops(model, [5, 2]) == FlopCount(forward=7)
    with pytest.raises(ValueError, match="two tokens"):
        estimate_model_flops(model, [1])


def test_extra_resident_adapters_do_not_inflate_useful_flops() -> None:
    single = build_model("gpt-oss-20b", device="meta", lora_rank=8, lora_scope="all")
    mixed = build_model(
        "gpt-oss-20b", device="meta", lora_rank=8, lora_scope="all", num_adapters=4
    )
    assert estimate_model_flops(single, [512, 514]) == estimate_model_flops(
        mixed, [512, 514]
    )


def test_packed_gpt_oss_reports_same_useful_work_with_fewer_resident_bytes() -> None:
    from loom.bench import gpt_oss_expert_precision
    from loom.models.gpt_oss.packed import PackedExperts

    model = build_model(
        "gpt-oss-20b", device="meta", dtype=torch.bfloat16, lora_rank=8, lora_scope="qv"
    )
    dense_count = estimate_model_flops(model, [512, 514])
    dense = gpt_oss_expert_precision(model, "eager", pretrained=True)
    parameters = sum(p.numel() for p in model.parameters())
    for layer in model.backbone.layers:
        layer.mlp.experts = PackedExperts(model.backbone.config, device="meta")
    packed = gpt_oss_expert_precision(model, "eager", pretrained=True)
    assert estimate_model_flops(model, [512, 514]) == dense_count
    assert sum(p.numel() for p in model.parameters()) == parameters
    logical = packed["logical_projection_elements"]
    assert logical == dense["logical_projection_elements"]
    assert packed["resident_projection_bytes"] == logical * 17 // 32
    assert dense["resident_projection_bytes"] == logical * 2
    assert packed["resident_format"] == "mxfp4_e2m1_e8m0"
    assert packed["forward_arithmetic"] == packed["input_gradient_arithmetic"] == "bf16"
    assert (
        packed["router_score_dtype"]
        == packed["router_weight_dtype"]
        == "torch.bfloat16"
    )


def test_packed_backend_switching_and_metadata() -> None:
    pytest.importorskip("triton")
    from loom.bench import gpt_oss_expert_precision
    from loom.kernels.mxfp4_moe import fused_forward, tile_fused_forward
    from loom.models.gpt_oss.experts import configure_experts
    from loom.models.gpt_oss.packed import PackedExperts

    model = build_model("gpt-oss-20b", device="meta", dtype=torch.bfloat16, lora_rank=8)
    for layer in model.backbone.layers:
        layer.mlp.experts = PackedExperts(model.backbone.config, device="meta")
    for backend, expected, decode in [
        ("fused-tiles", tile_fused_forward, "inside_gemm_tile"),
        ("fused", fused_forward, "temporary_bf16_projection"),
        ("eager", PackedExperts.forward, "temporary_bf16_projection"),
    ]:
        configure_experts(model.backbone, backend)
        assert model.backbone.layers[0].mlp.experts.forward.__func__ is expected
        metadata = gpt_oss_expert_precision(model, backend, pretrained=True)
        assert metadata["weight_decode"] == decode
