"""Activation families supported by Loom's gated MoE operators."""

from __future__ import annotations

from enum import StrEnum
from typing import Self


class MoEActivation(StrEnum):
    SWIGLU = "swiglu"
    CLAMPED_SWIGLU = "clamped_swiglu"
    CLIPPED_SWIGLU = "clipped_swiglu"
    SOFTCAPPED_SWIGLU = "softcapped_swiglu"
    GPT_OSS = CLIPPED_SWIGLU

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        return cls("clipped_swiglu") if value == "gpt_oss" else None
