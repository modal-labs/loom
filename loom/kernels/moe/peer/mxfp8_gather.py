"""Weighted peer gradients shared by the MXFP8 base adjoint and BF16 LoRA."""

from __future__ import annotations

import torch
from quack.blockscaled.operand import BlockScaledOperand
from torch import Tensor

from ...quack import gemm
from ...quantization.blockscaled_cast import cast_mxfp8_rows
from ...rounding_rng import RoundingReservation, SeedGenerator
from ..weights.blockscaled import NativePeerWeight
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
    act = BlockScaledOperand.from_parts(q, scales, "mxfp8_e4m3")
    weight = bank.materialize_adjoint(rounding_rng=weight_rng, cu=cu)
    return gemm(act, weight, cu_seqlens_m=cu, tuned=False), dy
