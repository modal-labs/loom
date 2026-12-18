from __future__ import annotations

import sys
from collections.abc import Sequence

import pytest
import torch

from loom.flops import FlopBatch, FlopCount
from loom.layers import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.models.gpt_oss import GptOss
from loom.models.muse_glimmer.model import MuseGlimmer
from loom.train import Trainer, batch_flop_count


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
    assert isinstance(model, GptOss)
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
    assert model.flop_count(FlopBatch(lengths=tuple(lengths))) == FlopCount(
        linear + attention, linear + 2 * attention, linear
    )


def test_muse_glimmer_gated_gqa_and_sliding_windows() -> None:
    model = build_model("muse-glimmer-1.5", device="meta")
    assert isinstance(model, MuseGlimmer)
    lengths = (2050, 3)
    rows = sum(lengths)
    width, q, kv, mid, vocab = 6656, 32 * 128, 2 * 128, 19968, 202048
    # Q, output and gate each use the full query width.
    block = width * (3 * q + 2 * kv + 3 * mid)
    head = (rows - len(lengths)) * width * vocab
    linear = 2 * (rows * 52 * block + head)
    # Only the long document extends beyond 2048, excluding 1 + 2 keys.
    full = sum(n * (n + 1) // 2 for n in lengths)
    attention = 4 * q * (13 * full + 39 * (full - 3))
    assert model.flop_count(FlopBatch(lengths=lengths)) == FlopCount(
        linear + attention, linear + 2 * attention, linear
    )


def test_custom_models_must_report_flops(monkeypatch: pytest.MonkeyPatch) -> None:
    model = torch.nn.Embedding(9, 9)
    setattr(model, "vocab_size", 9)
    monkeypatch.setattr(
        sys.modules[__name__], "build_custom", lambda **kwargs: model, raising=False
    )
    with pytest.raises(TypeError, match="flop_count"):
        build_model(f"{__name__}:build_custom", device="cpu")
    with pytest.raises(TypeError, match="flop_count"), Trainer(model, lr=1e-3):
        pass
    setattr(model, "flop_count", lambda batch: FlopCount(batch.tokens))
    assert batch_flop_count(model, [5, 2]) == FlopCount(forward=7)
    with pytest.raises(ValueError, match="two tokens"):
        batch_flop_count(model, [1])


def test_estimates_depend_on_the_workload_not_resident_adapters() -> None:
    base = build_model("gpt-oss-20b", device="meta")
    mixed = build_model("gpt-oss-20b", device="meta", lora_rank=8, num_adapters=4)
    assert isinstance(base, GptOss) and isinstance(mixed, GptOss)
    workload = FlopBatch(lengths=(512, 514), lora=LoRAConfig(64, train_unembed=False))
    assert base.flop_count(workload) == mixed.flop_count(workload)
    assert base.flop_count(workload) != base.flop_count(
        FlopBatch(lengths=workload.lengths)
    )
    # The resident adapter trains the head, but the requested one does not.
    head = mixed.lm_head
    assert isinstance(head, LoRALinear)
    assert head.flop_count(workload).backward_weight == 0


def test_packed_gpt_oss_reports_same_useful_work_with_fewer_resident_bytes() -> None:
    from loom.models.gpt_oss.packed import PackedExperts

    model = build_model(
        "gpt-oss-20b",
        device="meta",
        dtype=torch.bfloat16,
        lora_adapters=[LoRAConfig(8, train_mlp=False, train_unembed=False)],
    )
    assert isinstance(model, GptOss)
    dense_count = batch_flop_count(model, [512, 514])
    dense = model.expert_precision(pretrained=True)
    parameters = sum(p.numel() for p in model.parameters())
    for layer in model.backbone.layers:
        layer.mlp.experts = PackedExperts(model.backbone.config, device="meta")
    packed = model.expert_precision(pretrained=True)
    assert batch_flop_count(model, [512, 514]) == dense_count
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


def test_packed_reference_metadata() -> None:
    from loom.models.gpt_oss.experts import configure_experts
    from loom.models.gpt_oss.packed import PackedExperts

    model = build_model("gpt-oss-20b", device="meta", dtype=torch.bfloat16, lora_rank=8)
    assert isinstance(model, GptOss)
    for layer in model.backbone.layers:
        layer.mlp.experts = PackedExperts(model.backbone.config, device="meta")
    configure_experts(model.backbone)
    assert (
        model.backbone.layers[0].mlp.experts.forward.__func__ is PackedExperts.forward
    )
    assert (
        model.expert_precision(pretrained=True)["weight_decode"]
        == "temporary_bf16_projection"
    )
