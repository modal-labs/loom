"""Shared types for Loom's MoE operators."""

from __future__ import annotations

from enum import StrEnum

from ..kernels.rounding import RoundingKey

# Stochastic rounding sites for gate/up and down, respectively.
type MoEGradKeys = tuple[RoundingKey | None, RoundingKey | None]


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
