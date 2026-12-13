"""Weighted peer gradients shared by the MXFP8 base adjoint and BF16 LoRA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from quack.blockscaled.operand import BlockScaledOperand
from quack.gemm_interface import gemm
from torch import Tensor

from .blockscaled_moe import NativeFP4Weight
from .inkling_dequant_cuda import cast_mxfp8_rows
from .nvlink_moe import PeerPlan
from .rounding_rng import RoundingReservation, SeedGenerator
from .triton_utils import next_power_of_2


@torch.no_grad()
def gather_down_grad(
    source: Tensor,
    cu: Tensor,
    bank: NativeFP4Weight,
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
    weight = bank.materialize_adjoint(rounding_rng=weight_rng)
    return gemm(act, weight, cu_seqlens_m=cu, tuned=False), dy


@triton.jit
def _push_weighted_dy(
    Grad: tl.tensor,
    Weights: tl.tensor,
    Saved: tl.tensor,
    DS: tl.tensor,
    Dest: tl.tensor,
    Ptrs: tl.tensor,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    B: tl.constexpr,
) -> None:
    slot = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    valid = col < H
    grad = tl.load(Grad + (slot // TOPK) * H + col, valid, 0).to(tl.float32)
    weight = tl.load(Weights + slot)
    dest = tl.load(Dest + slot)
    base = tl.load(Ptrs + (dest >> 32)).to(tl.pointer_type(tl.bfloat16))
    tl.store(base + (dest & 0xFFFFFFFF) * H + col, grad * weight, valid)
    if DS is not None:
        y = tl.load(Saved + slot * H + col, valid, 0).to(tl.float32)
        tl.store(DS + slot, tl.sum(grad * y, 0))


@torch.no_grad()
def push_down_grad(
    grad: Tensor,
    scores: Tensor,
    saved: Tensor | None,
    source: Tensor,
    dest: Tensor,
    cu: Tensor,
    bank: NativeFP4Weight,
    route: PeerPlan,
    topk: int,
    *,
    rounding: RoundingReservation | None = None,
    weight_rng: SeedGenerator | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Send each weighted gradient to its expert and reduce the router gradient locally."""
    hidden = grad.size(1)
    ds = None if saved is None else torch.empty_like(scores)
    route.synchronize()
    _push_weighted_dy[(scores.numel(),)](
        grad,
        scores,
        saved,
        ds,
        dest,
        route.pointers,
        hidden,
        topk,
        next_power_of_2(hidden),
        num_warps=8,
    )
    route.synchronize()
    dy = grad.new_empty((source.numel(), hidden))
    q, scales = cast_mxfp8_rows(
        dy, cu, local_rows=(route.buffers[0][0], source), rounding=rounding
    )
    act = BlockScaledOperand.from_parts(q, scales, "mxfp8_e4m3")
    weight = bank.materialize_adjoint(rounding_rng=weight_rng)
    return gemm(act, weight, cu_seqlens_m=cu, tuned=False), dy, ds
