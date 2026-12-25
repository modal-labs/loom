"""Grouped LoRA projections for batches containing multiple adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.grouped_linear import grouped_linear
from ..kernels.moe.lora import validate_factors

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertWeight


def validate_mixed_lora(
    states: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor,
    *,
    gated: bool,
) -> None:
    """Check the adapter-major banks and the source-token slot assignment."""
    if (
        states.ndim != 2
        or adapter_slots.shape != (states.size(0),)
        or adapter_slots.dtype not in (torch.int32, torch.int64)
        or adapter_slots.device != states.device
    ):
        raise ValueError(
            "adapter_slots must be one integer per source token on the states device"
        )
    if lora is None:
        raise ValueError("adapter_slots requires stacked adapter-major LoRA factors")
    experts, width, hidden = gate_up.shape
    inner = width // 2 if gated else width
    if (
        (gated and width % 2)
        or states.size(1) != hidden
        or down.shape != (experts, hidden, inner)
    ):
        raise ValueError("stacked LoRA factors require matching expert projections")
    validate_factors(lora, down.shape, states.device, gated=gated, stacked=True)
    adapters = lora[0].size(0)
    valid = ((adapter_slots >= 0) & (adapter_slots < adapters)).all() & (
        adapter_slots[1:] >= adapter_slots[:-1]
    ).all()
    message = "source adapter slots must be sorted and inside the stacked LoRA bank"
    if states.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def project_by_adapter(rows: Tensor, weights: Tensor, slots: Tensor) -> Tensor:
    """Project contiguous source spans directly with their adapter's weight."""
    if not rows.size(0):
        return F.linear(rows, weights[0].to(rows.dtype))
    ends = torch.searchsorted(
        slots,
        torch.arange(1, weights.size(0) + 1, device=slots.device, dtype=slots.dtype),
    ).int()
    return grouped_linear(rows, weights, ends, use_cute=True)
