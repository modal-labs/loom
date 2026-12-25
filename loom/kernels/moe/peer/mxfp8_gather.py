"""Weighted peer gradients shared by the MXFP8 base adjoint and BF16 LoRA."""

from __future__ import annotations

import torch
from torch import Tensor

from ...blockscaled.rows import cast_mxfp8_rows
from ..weights.blockscaled import NativePeerWeight
from .nvlink import PeerPlan


@torch.no_grad()
def gather_down_grad(
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    route: PeerPlan,
    topk: int,
) -> tuple[Tensor, Tensor]:
    """Return the down projection's input gradient and its BF16 residual gradient."""
    dy = torch.empty(
        (source.numel(), bank.shape[1]), device=source.device, dtype=torch.bfloat16
    )
    packed = cast_mxfp8_rows(
        dy,
        cu,
        gather=(route.pointers, route.weight_pointers, source, topk),
        rounding=bank.activation_rounding(),
    )
    return bank.project_adjoint(packed, cu), dy
