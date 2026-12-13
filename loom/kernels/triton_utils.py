"""Shared helpers for Triton kernels and their launchers."""

from __future__ import annotations

import triton


@triton.constexpr_function
def next_power_of_2(n: int) -> int:
    """Keep tile sizes constexpr even when SGLang overrides Triton's helper."""
    return 1 << (n - 1).bit_length() if n > 0 else 0
