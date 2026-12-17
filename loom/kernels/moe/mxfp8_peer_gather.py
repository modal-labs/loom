"""Weighted peer gradients shared by the MXFP8 base adjoint and BF16 LoRA."""

from __future__ import annotations

import torch
from torch import Tensor

from ..rounding_rng import RoundingReservation, SeedGenerator
from .blockscaled import NativePeerWeight, _project_adjoint
from .inkling_dequant_cuda import cast_mxfp8_rows
from .nvlink import PeerPlan


@torch.no_grad()
def gather_down_grad(
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    route: PeerPlan,
    topk: int,
    *,
    rounding: RoundingReservation | None = None,
    weight_rng: SeedGenerator | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the down projection's input gradient and its BF16 residual gradient."""
    dy = torch.empty(
        (source.numel(), bank.shape[1]), device=source.device, dtype=torch.bfloat16
    )
    q, scales = cast_mxfp8_rows(
        dy,
        cu,
        gather=(route.pointers, route.weight_pointers, source, topk),
        rounding=rounding,
    )
    return _project_adjoint(
        q, cu, bank, scales=scales, rounding=None, weight_rng=weight_rng
    ), dy
