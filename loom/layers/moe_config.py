"""Activation families supported by Loom's MoE operators."""

from __future__ import annotations

from enum import StrEnum
from typing import Self


class MoEActivation(StrEnum):
    SWIGLU = "swiglu"
    CLAMPED_SWIGLU = "clamped_swiglu"
    CLIPPED_SWIGLU = "clipped_swiglu"
    SOFTCAPPED_SWIGLU = "softcapped_swiglu"
    CLAMPED_RELU2 = "clamped_relu2"
    GPT_OSS = CLIPPED_SWIGLU

    @property
    def gated(self) -> bool:
        return self is not MoEActivation.CLAMPED_RELU2

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        return cls("clipped_swiglu") if value == "gpt_oss" else None
