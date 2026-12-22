from __future__ import annotations

import json

import pytest
import torch

from loom import DType, ParameterNumerics


def test_public_dtypes_and_policy_json_roundtrip() -> None:
    for native in (torch.float32, torch.float16, torch.bfloat16):
        assert DType.from_torch(native).as_torch() == native
        assert not DType.from_torch(native).is_block_scaled
    for packed in (DType.FP8_BLOCK, DType.MXFP8, DType.MXFP4, DType.NVFP4):
        assert packed.is_block_scaled
        with pytest.raises(ValueError, match="block-scaled"):
            packed.as_torch()
    assert (
        ParameterNumerics.from_dict({"storage": "fp8_block"}).storage is DType.FP8_BLOCK
    )
    with pytest.raises(ValueError):
        DType.from_torch(torch.uint8)

    policy = ParameterNumerics(
        storage=DType.MXFP4,
        forward=DType.BF16,
        backward=DType.FP16,
        master=DType.FP32,
        gradient=DType.FP32,
        forward_all_gather=DType.MXFP4,
        backward_all_to_all=DType.BF16,
        gradient_reduce_scatter=DType.FP32,
    )
    wire = json.loads(json.dumps(policy.to_dict()))
    assert wire["storage"] == "mxfp4" and wire["gradient_all_reduce"] is None
    assert ParameterNumerics.from_dict(wire) == policy


@pytest.mark.parametrize(
    "malformed",
    [
        [],
        {"unknown_field": "fp32"},
        {"storage": None},
        {"forward": "guessed"},
        {"master": "fp16"},
        {"storage": "bf16", "forward_all_gather": "mxfp8"},
        {"gradient": None, "gradient_all_reduce": "bf16"},
    ],
)
def test_malformed_parameter_policy(
    malformed: list[object] | dict[str, str | None],
) -> None:
    with pytest.raises(ValueError):
        ParameterNumerics.from_dict(malformed)
