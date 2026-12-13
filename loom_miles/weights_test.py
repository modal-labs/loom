from __future__ import annotations

from argparse import Namespace

import pytest
import torch

from loom._testing import build_test_gpt_oss


def test_miles_rollout_buckets() -> None:
    miles = pytest.importorskip(
        "miles.backends.training_utils.weight_update.hf_weight_iterator"
    )
    from loom_miles.weights import LoomWeightIterator

    model = build_test_gpt_oss(dtype=torch.bfloat16, lora_rank=4, lora_scope="tinker")
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_()
    iterator = LoomWeightIterator.build(
        Namespace(
            update_weight_buffer_size=4096, sglang_experts_shared_outer_loras=True
        ),
        model,
        required_placement=miles.WeightUpdatePlacement(gather_pp=True),
        model_name="gpt_oss",
        quantization_config={"quant_method": "mxfp4"},
    )
    with pytest.raises(ValueError, match="Full weight updates"):
        list(iterator.iter_hf_weights(None))
    assert iterator.materialize_adapter(None, materialize=False) == {}
    buckets = iterator.iter_hf_weights(
        None, include_base=False, adapters=[("miles_lora", None)]
    )
    weights = dict(item for bucket in buckets for item in bucket)
    expected = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        value = p.detach().bfloat16()
        if ".expert_lora." in name:
            bank, attr = name.split(".expert_lora.")
            proj, factor = attr.split("_")
            name = f"{bank}.{proj}_proj.lora_{factor}.weight"
            if attr in ("gate_A", "up_A", "down_B"):
                value = value.unsqueeze(0)
        expected[f"miles_lora:{name}"] = value
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
