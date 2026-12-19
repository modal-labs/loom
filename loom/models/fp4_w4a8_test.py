from __future__ import annotations

import pytest

from loom.models import build_model
from loom.models.fp4 import FP4ExpertBank, FP4Model
from loom.numerics import DType
from loom.train import TrainingConfig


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
    assert precision["forward_arithmetic"] == DType.MXFP4
    assert precision["forward_activation_dtype"] == DType.MXFP8
    assert precision["input_gradient_arithmetic"] == DType.MXFP8
    for bank in model.expert_banks():
        assert isinstance(bank, FP4ExpertBank)
        assert bank.activation_format == DType.MXFP8

    nvfp4_model = build_model("kimi-k2.6-nvfp4", device="meta")
    assert isinstance(nvfp4_model, FP4Model)
    with pytest.raises(ValueError, match="native NVFP4 experts"):
        nvfp4_model.configure_training(
            TrainingConfig(expert_compute=DType.MXFP8, expert_grad_rounding="nearest")
        )
