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


@pytest.mark.parametrize("name", ["tiny-dense", "tiny-moe"])
@pytest.mark.parametrize("rank", [0, 5])
def test_tiny_full_and_adapter_backward(name: str, rank: int) -> None:
    model = build_model(name, lora_rank=rank)
    lengths = [3, 6, 2]
    rows, h, mlp, vocab, layers = sum(lengths), 64, 128, 512, 2
    pairs = visible_pairs(lengths)
    targets = rows - len(lengths)
    ff = 2 * h * mlp if name == "tiny-dense" else h * 4 + 2 * (2 * h * mlp)
    linear = 2 * (rows * layers * (4 * h * h + ff) + targets * h * vocab)
    attention = 4 * layers * pairs * h
    adapter = 2 * rows * layers * 2 * rank * (h + h)
    forward = linear + adapter + attention
    if rank:
        # The first base Q/K/V consume frozen embeddings. The first Q and V
        # adapter A have no dX, and K has no adjoint in the first QK^T.
        linear_dx = linear - 2 * rows * 3 * h**2
        adapter_dx = adapter - 2 * rows * 2 * rank * h
        attn_dx = 2 * attention - 2 * pairs * h
        expected = FlopCount(forward, linear_dx + adapter_dx + attn_dx, adapter)
    else:
        expected = FlopCount(forward, linear + 2 * attention, linear)
    assert estimate_model_flops(model, lengths) == expected


@pytest.mark.parametrize(
    "name,blocks,width,q_heads,kv_heads,head,experts,top_k,ff,vocab",
    [
        ("gpt-oss-tiny", 2, 64, 4, 2, 16, 4, 2, 64, 512),
        ("gpt-oss-20b", 24, 2880, 64, 8, 64, 32, 4, 2880, 201088),
    ],
)
def test_gpt_oss_gqa_window_and_active_experts(
    name: str,
    blocks: int,
    width: int,
    q_heads: int,
    kv_heads: int,
    head: int,
    experts: int,
    top_k: int,
    ff: int,
    vocab: int,
) -> None:
    pytest.importorskip("transformers")
    model = build_model(name, device="meta")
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


@pytest.mark.parametrize("rank", [0, 3])
def test_deepseek_mla_shared_experts_and_adapter_input_paths(rank: int) -> None:
    transformers = pytest.importorskip("transformers")
    from loom.layers import attach_lora
    from loom.models.deepseek_v3 import DeepseekV3LM

    cfg = build_model("deepseek-v3-tiny").model.config
    # Different QK and V dimensions catch using Q's width for the PV GEMM.
    cfg.v_head_dim = 12
    model = DeepseekV3LM(
        transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager"),
        rank,
    )
    if rank:
        attach_lora(model, rank)
    lengths = [4, 2]
    rows, hidden, heads = sum(lengths), 64, 4
    qk, v, rq, rkv, rotary, nope = 16, 12, 32, 16, 8, 8
    projections = [
        (hidden, rq),
        (rq, heads * qk),
        (hidden, rkv + rotary),
        (rkv, heads * (nope + v)),
    ]
    attn_linear = sum(i * o for i, o in projections) + heads * v * hidden
    dense = 3 * hidden * 128
    routed = hidden * 8 + (2 + 1) * 3 * hidden * 32  # router, top-2, shared
    predictions = rows - len(lengths)
    linear = 2 * (
        rows * (2 * attn_linear + dense + routed) + predictions * hidden * 512
    )
    attn = 2 * 2 * visible_pairs(lengths) * heads * (qk + v)
    adapter = 2 * rows * 2 * rank * sum(i + o for i, o in projections)
    dx = linear + adapter + 2 * attn
    if rank:
        # Only the first layer's compression projections (and their adapter A)
        # can omit the input gradient. Both expansion projections need it.
        dx -= 2 * rows * hidden * (rq + (rkv + rotary) + 2 * rank)
    assert estimate_model_flops(model, lengths) == FlopCount(
        linear + attn + adapter, dx, adapter if rank else linear
    )


def test_custom_provider_can_supply_or_omit_estimate() -> None:
    model = torch.nn.Embedding(9, 9)
    assert estimate_model_flops(model, [3]) is None
    model.estimate_flops = lambda lengths: FlopCount(sum(lengths), 0, 0)
    assert estimate_model_flops(model, [5, 2]).total == 7
    with pytest.raises(ValueError, match="two tokens"):
        estimate_model_flops(model, [1])


def test_extra_resident_adapters_do_not_inflate_useful_flops() -> None:
    pytest.importorskip("transformers")
    options = {"device": "meta", "lora_rank": 8, "lora_scope": "all"}
    single = build_model("gpt-oss-tiny", **options)
    mixed = build_model("gpt-oss-tiny", num_adapters=4, **options)
    assert estimate_model_flops(single, [512, 514]) == estimate_model_flops(
        mixed, [512, 514]
    )


def test_packed_gpt_oss_reports_same_useful_work_with_fewer_resident_bytes() -> None:
    pytest.importorskip("transformers")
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
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    from loom.bench import gpt_oss_expert_precision
    from loom.kernels.mxfp4_moe import fused_forward, tile_fused_forward
    from loom.models.gpt_oss.experts import configure_experts
    from loom.models.gpt_oss.packed import PackedExperts

    model = build_model(
        "gpt-oss-tiny", device="meta", dtype=torch.bfloat16, lora_rank=8
    )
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
