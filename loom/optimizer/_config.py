"""Shared optimizer configuration validation."""

from __future__ import annotations

from dataclasses import dataclass

from ..numerics import DType


@dataclass(frozen=True, kw_only=True)
class AdamWConfig:
    """AdamW with FP32 updates and optional stochastically rounded BF16 moments."""

    name = "AdamW"
    moment_dtype: DType = DType.FP32

    def __post_init__(self) -> None:
        object.__setattr__(self, "moment_dtype", DType(self.moment_dtype))
        if self.moment_dtype not in (DType.FP32, DType.BF16):
            raise ValueError("AdamW moments must be fp32 or bf16")


@dataclass(frozen=True, kw_only=True)
class MuonAdamWConfig:
    """RMS-matched Muon for hidden matrices and AdamW for all other weights.

    Full fine-tuning only. Both updates use one learning rate and FP32 state.
    """

    name = "MuonAdamW"


def validate_offload_fraction(value: float) -> float:
    """Validate the target fraction of optimizer state to offload.

    Loom rounds the byte budget up to whole parameters and keeps their
    state in pinned host memory between updates.
    """
    message = "offload_optimizer_state must be a fraction between 0 and 1"
    if not isinstance(value, (int, float)):
        raise TypeError(message)
    if not 0 <= value <= 1:
        raise ValueError(message)
    return float(value)
