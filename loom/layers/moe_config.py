"""Activation families supported by Loom's MoE operators."""

from __future__ import annotations

from enum import StrEnum


class MoEActivation(StrEnum):
    SWIGLU = "swiglu"
    CLAMPED_SWIGLU = "clamped_swiglu"
    CLIPPED_SWIGLU = "clipped_swiglu"
    SOFTCAPPED_SWIGLU = "softcapped_swiglu"
    RELU2 = "relu2"
    CLAMPED_RELU2 = "clamped_relu2"

    @property
    def gated(self) -> bool:
        return self not in (MoEActivation.RELU2, MoEActivation.CLAMPED_RELU2)
