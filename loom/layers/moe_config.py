"""Activation families supported by Loom's MoE operators."""

from __future__ import annotations

from enum import StrEnum


class MoEActivation(StrEnum):
    SWIGLU = "swiglu"
    CLAMPED_SWIGLU = "clamped_swiglu"
    CLIPPED_SWIGLU = "clipped_swiglu"
    SOFTCAPPED_SWIGLU = "softcapped_swiglu"
    CLAMPED_RELU2 = "clamped_relu2"

    @property
    def gated(self) -> bool:
        return self is not MoEActivation.CLAMPED_RELU2
