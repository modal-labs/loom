from __future__ import annotations

import pytest
import torch

from loom.kernels.moe.mxfp4_reference import decode_weight, unpack_mxfp4_to_e4m3
from loom.models import build_model
from loom.models.fp4 import FP4ExpertBank, FP4Model
from loom.numerics import DType
from loom.train import TrainingConfig


def test_unpack_mxfp4_to_e4m3_matches_decode_weight_for_all_codes() -> None:
    torch.manual_seed(17)
    # Cover every possible packed byte (all 16x16 E2M1 nibble pairs).
    all_bytes = torch.arange(256, dtype=torch.uint8).view(1, 16, 1, 16)
    scales = torch.randint(118, 134, (1, 16, 1), dtype=torch.uint8)

    e4m3 = unpack_mxfp4_to_e4m3(all_bytes)
    assert e4m3.dtype == torch.float8_e4m3fn
    assert e4m3.shape == (1, 16, 32)

    scale_f32 = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)
    torch.testing.assert_close(
        (e4m3.float() * scale_f32).to(torch.bfloat16),
        decode_weight(all_bytes, scales),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("preset", ["kimi-k3", "deepseek-v4.1-flash"])
def test_mxfp4_models_allow_w4a8_expert_compute_and_nvfp4_rejects_it(
    preset: str,
) -> None:
    model = build_model(preset, device="meta")
    assert isinstance(model, FP4Model)
    model.configure_training(
        TrainingConfig(expert_compute=DType.MXFP8, expert_grad_rounding="nearest")
    )
    precision = model.expert_precision(pretrained=True)
    assert precision["resident_dtype"] == DType.MXFP4
    assert precision["forward_arithmetic"] == DType.MXFP8
    assert precision["input_gradient_arithmetic"] == DType.MXFP8
    for bank in model.expert_banks():
        assert isinstance(bank, FP4ExpertBank)
        assert bank.forward_dtype == DType.MXFP8

    nvfp4_model = build_model("kimi-k2.6-nvfp4", device="meta")
    assert isinstance(nvfp4_model, FP4Model)
    with pytest.raises(ValueError, match="native NVFP4 experts"):
        nvfp4_model.configure_training(
            TrainingConfig(expert_compute=DType.MXFP8, expert_grad_rounding="nearest")
        )
