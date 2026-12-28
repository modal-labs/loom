"""Shared types for Loom's MoE operators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..kernels.rounding import RoundingKey


@dataclass(frozen=True, slots=True, kw_only=True)
class MoEGradKeys:
    """Supply a separate rounding key for each projection that uses stochastic rounding."""

    gate_up: RoundingKey | None = None
    down: RoundingKey | None = None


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
