"""Combine routed expert outputs in the supplied slot order with BF16 rounding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2
from .routed_gather import route_adjoint


@triton.jit
def _mix_forward(
    Values: tl.tensor,
    Weights: tl.tensor,
    Inverse: tl.tensor,
    Out: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    SNAPSHOT: tl.tensor = None,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, WIDTH)
    combined = tl.full((WIDTH,), 0, tl.float32)
    for slot in tl.static_range(K):
        offset = token * K + slot
        row = offset if Inverse is None else tl.load(Inverse + offset).to(tl.int64)
        value = tl.load(Values + row * H + h, h < H, 0).to(tl.float32)
        if SNAPSHOT is not None:
            tl.store(SNAPSHOT + offset * H + h, value, h < H)
        weight = tl.load(Weights + offset).to(tl.float32)
        term = (weight * value).to(tl.bfloat16).to(tl.float32)
        combined = (combined + term).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + token * H + h, combined, h < H)


class MixExperts(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor | None, Tensor, Tensor],
        values: Tensor,
        weights: Tensor,
        permutation: Tensor,
        inverse: Tensor,
    ) -> Tensor:
        tokens, top_k = weights.shape
        hidden = values.size(1)
        out = values.new_empty(tokens, hidden)
        ctx.save_for_backward(
            values if ctx.needs_input_grad[1] else None, weights, permutation
        )
        if not tokens:
            return out
        _mix_forward[(tokens,)](
            values,
            weights,
            inverse,
            out,
            hidden,
            top_k,
            WIDTH=next_power_of_2(hidden),
            # HF rounds each weighted expert contribution before adding it.
            # BF16 FMA contraction changes top-k choices in downstream layers.
            enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor | None, Tensor, Tensor],
        grad: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        values, weights, permutation = ctx.saved_tensors
        dvalues, dweights = route_adjoint(
            grad, values, permutation, weights, ordered=True
        )
        return dvalues, dweights, None, None


def ordered_sum(rows: Tensor, scores: Tensor, order: Tensor, inverse: Tensor) -> Tensor:
    """Round weighted contributions and each addition to BF16 in top-k order."""
    if rows.is_cuda:
        return MixExperts.apply(rows.contiguous(), scores.contiguous(), order, inverse)
    values = rows.index_select(0, inverse).view(*scores.shape, rows.size(-1))
    terms = (values * scores.unsqueeze(-1)).to(torch.bfloat16)
    out = terms[:, 0]
    for term in terms.unbind(dim=1)[1:]:
        out = out + term
    return out
