"""Combine routed expert outputs in the supplied slot order with BF16 rounding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _mix_forward(
    Values: tl.tensor,
    Weights: tl.tensor,
    Inverse: tl.tensor,
    Bias: tl.tensor,
    Experts: tl.tensor,
    Out: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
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
        if HAS_BIAS:
            expert = tl.load(Experts + offset)
            bias = tl.load(Bias + expert * H + h, h < H, 0).to(tl.float32)
            value = (value + bias).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(Weights + offset).to(tl.float32)
        term = (weight * value).to(tl.bfloat16).to(tl.float32)
        combined = (combined + term).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + token * H + h, combined, h < H)


@triton.jit
def _mix_backward(
    Grad: tl.tensor,
    Values: tl.tensor,
    Weights: tl.tensor,
    Permutation: tl.tensor,
    Bias: tl.tensor,
    Experts: tl.tensor,
    DValues: tl.tensor,
    DWeights: tl.tensor,
    GRAD_ROW_STRIDE: tl.tensor,
    GRAD_COL_STRIDE: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, WIDTH)
    slot = tl.load(Permutation + row).to(tl.int64)
    token = slot // K
    dy = tl.load(Grad + token * GRAD_ROW_STRIDE + h * GRAD_COL_STRIDE, h < H, 0).to(
        tl.float32
    )
    value = tl.load(Values + row * H + h, h < H, 0).to(tl.float32)
    if HAS_BIAS:
        expert = tl.load(Experts + slot)
        bias = tl.load(Bias + expert * H + h, h < H, 0).to(tl.float32)
        value = (value + bias).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(Weights + slot).to(tl.float32)
    tl.store(DValues + row * H + h, dy * weight, h < H)
    dot = tl.sum((dy * value).to(tl.bfloat16).to(tl.float32), axis=0)
    tl.store(DWeights + slot, dot)


class MixExperts(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None],
        values: Tensor,
        weights: Tensor,
        permutation: Tensor,
        inverse: Tensor,
        bias: Tensor | None,
        experts: Tensor | None,
    ) -> Tensor:
        tokens, top_k = weights.shape
        hidden = values.size(1)
        out = values.new_empty(tokens, hidden)
        ctx.save_for_backward(values, weights, permutation, bias, experts)
        if not tokens:
            return out
        _mix_forward[(tokens,)](
            values,
            weights,
            inverse,
            bias,
            experts,
            out,
            hidden,
            top_k,
            WIDTH=next_power_of_2(hidden),
            HAS_BIAS=bias is not None,
            # HF rounds each weighted expert contribution before adding it.
            # BF16 FMA contraction changes top-k choices in downstream layers.
            enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None],
        grad: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, None, None, None, None]:
        values, weights, permutation, bias, experts = ctx.saved_tensors
        dvalues, dweights = ordered_adjoint(
            grad, values, permutation, weights, bias, experts
        )
        return dvalues, dweights, None, None, None, None


def ordered_adjoint(
    grad: Tensor,
    values: Tensor,
    permutation: Tensor,
    weights: Tensor,
    bias: Tensor | None = None,
    experts: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute value gradients and BF16-rounded score dot products."""
    rows, hidden = values.shape
    dvalues = torch.empty_like(values)
    dweights = torch.empty_like(weights)
    if not rows:
        return dvalues, dweights
    _mix_backward[(rows,)](
        grad,
        values,
        weights,
        permutation,
        bias,
        experts,
        dvalues,
        dweights,
        *grad.stride(),
        hidden,
        weights.size(1),
        WIDTH=next_power_of_2(hidden),
        HAS_BIAS=bias is not None,
    )
    return dvalues, dweights


def ordered_sum(rows: Tensor, scores: Tensor, order: Tensor, inverse: Tensor) -> Tensor:
    """Round weighted contributions and each addition to BF16 in top-k order."""
    if rows.is_cuda:
        return MixExperts.apply(
            rows.contiguous(), scores.contiguous(), order, inverse, None, None
        )
    values = rows.index_select(0, inverse).view(*scores.shape, rows.size(-1))
    terms = (values * scores.unsqueeze(-1)).to(torch.bfloat16)
    out = terms[:, 0]
    for term in terms.unbind(dim=1)[1:]:
        out = out + term
    return out
