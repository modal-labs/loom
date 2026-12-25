"""Shared-outer LoRA operands for local and peer-routed experts."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..grouped_linear import FactorProjection, grouped_linear


def validate_factors(
    factors: tuple[Tensor, ...],
    down_shape: tuple[int, ...],
    device: torch.device,
    *,
    gated: bool,
    stacked: bool = False,
) -> int:
    """Check the optional gate, up and down A/B pairs and return the unpadded rank."""
    count = 6 if gated else 4
    if len(factors) != count or factors[0].ndim != (3 if stacked else 2):
        raise ValueError(
            f"expected {count} LoRA factors with matching adapter dimensions"
        )
    experts, hidden, intermediate = down_shape
    rank = factors[0].size(-2)
    prefix = factors[0].shape[:-2]
    # Gate/up A and down B are shared across experts.
    up = ((*prefix, rank, hidden), (*prefix, experts, intermediate, rank))
    down = ((*prefix, experts, rank, intermediate), (*prefix, hidden, rank))
    shapes = up + up + down if gated else up + down
    if (
        rank < 1
        or (stacked and not prefix[0])
        or any(
            w.shape != shape or w.device != device or not w.is_floating_point()
            for w, shape in zip(factors, shapes, strict=True)
        )
    ):
        raise ValueError("invalid shapes or devices for shared-outer LoRA factors")
    return rank


def source_weight(factors: tuple[Tensor, ...]) -> Tensor:
    """Project the source once, before duplicating rows for the top-k routes."""
    if len(factors) == 4:
        return factors[0]
    return torch.cat((factors[0], factors[2]), dim=-2)


def pad_shared(shared: Tensor, padding: int, *, gated: bool) -> Tensor:
    """Align each source projection independently."""
    if not padding:
        return shared
    if not gated:
        return F.pad(shared, (0, padding))
    return F.pad(shared.unflatten(-1, (2, -1)), (0, padding)).flatten(-2)


def expert_factors(
    factors: tuple[Tensor, ...], padding: int, dtype: torch.dtype
) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
    """Align expert factors and place stacked adapters in (expert, adapter) order.

    Keep shared down-B in its original dtype for the reduction across experts.
    """
    gate_b = factors[1] if len(factors) == 6 else None
    _, up_b, down_a, down_b = factors[-4:]
    if padding:
        if gate_b is not None:
            gate_b = F.pad(gate_b, (0, padding))
        up_b = F.pad(up_b, (0, padding))
        down_a = F.pad(down_a, (0, 0, 0, padding))
        down_b = F.pad(down_b, (0, padding))
    if down_b.ndim == 3:

        def expert_major(w: Tensor) -> Tensor:
            return (
                w.transpose(0, 1)
                .to(dtype, memory_format=torch.contiguous_format)
                .flatten(0, 1)
            )

        if gate_b is not None:
            gate_b = expert_major(gate_b)
        up_b, down_a = expert_major(up_b), expert_major(down_a)
    else:
        down_a, down_b = down_a.to(dtype), down_b.to(dtype)
    return gate_b, up_b, down_a, down_b


def gate_deltas(
    shared: Tensor, gate_b: Tensor | None, up_b: Tensor, cu: Tensor
) -> tuple[Tensor | None, Tensor]:
    if gate_b is None:
        return None, FactorProjection.apply(
            shared.contiguous(), up_b.to(shared.dtype), cu
        )
    gate, up = shared.chunk(2, dim=-1)
    return (
        FactorProjection.apply(gate.contiguous(), gate_b.to(shared.dtype), cu),
        FactorProjection.apply(up.contiguous(), up_b.to(shared.dtype), cu),
    )


def grouped_deltas(
    shared: Tensor, gate_b: Tensor | None, up_b: Tensor, ends: Tensor
) -> tuple[Tensor | None, Tensor]:
    """Grouped projections with automatic alignment for Torch and mixed adapters."""
    gate = None
    if gate_b is not None:
        gate_r, shared = shared.chunk(2, dim=-1)
        gate = grouped_linear(gate_r, gate_b, ends, use_cute=True)
    return gate, grouped_linear(shared, up_b, ends, use_cute=True)
