"""Shared optimizer configuration validation."""

from __future__ import annotations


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
