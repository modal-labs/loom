"""Shared-outer LoRA operands for local and peer-routed experts."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..grouped_linear import FactorProjection


def validate_factors(
    factors: tuple[Tensor, ...],
    down_shape: tuple[int, ...],
    device: torch.device,
    *,
    stacked: bool = False,
) -> int:
    """Check gate, up and down A/B pairs and return the unpadded rank."""
    if len(factors) != 6 or factors[0].ndim != (3 if stacked else 2):
        raise ValueError("expected six LoRA factors with matching adapter dimensions")
    experts, hidden, intermediate = down_shape
    rank = factors[0].size(-2)
    prefix = factors[0].shape[:-2]
    # Gate/up A and down B are shared across experts.
    gate_up = ((*prefix, rank, hidden), (*prefix, experts, intermediate, rank))
    down = ((*prefix, experts, rank, intermediate), (*prefix, hidden, rank))
    if (
        rank < 1
        or (stacked and not prefix[0])
        or any(
            w.shape != shape or w.device != device or not w.is_floating_point()
            for w, shape in zip(factors, gate_up + gate_up + down, strict=True)
        )
    ):
        raise ValueError("invalid shapes or devices for shared-outer LoRA factors")
    return rank


def pad_shared(shared: Tensor, padding: int) -> Tensor:
    """Align gate-A and up-A independently, after projecting the source rows."""
    if not padding:
        return shared
    return F.pad(shared.unflatten(-1, (2, -1)), (0, padding)).flatten(-2)


def expert_factors(
    factors: tuple[Tensor, ...], padding: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Align the four remaining projections without padding the master weights."""
    _, gate_b, _, up_b, down_a, down_b = factors
    if padding:
        gate_b = F.pad(gate_b, (0, padding))
        up_b = F.pad(up_b, (0, padding))
        down_a = F.pad(down_a, (0, 0, 0, padding))
        down_b = F.pad(down_b, (0, padding))
    return gate_b, up_b, down_a, down_b


def gate_deltas(
    shared: Tensor, gate_b: Tensor, up_b: Tensor, cu: Tensor
) -> tuple[Tensor, Tensor]:
    gate, up = shared.chunk(2, dim=-1)
    return (
        FactorProjection.apply(gate.contiguous(), gate_b.to(shared.dtype), cu),
        FactorProjection.apply(up.contiguous(), up_b.to(shared.dtype), cu),
    )
