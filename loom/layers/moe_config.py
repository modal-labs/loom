"""Activation families supported by Loom's gated MoE operators."""

from enum import Enum


class MoEActivation(str, Enum):
    SWIGLU = "swiglu"
    GPT_OSS = "gpt_oss"
    SOFTCAPPED_SWIGLU = "softcapped_swiglu"
