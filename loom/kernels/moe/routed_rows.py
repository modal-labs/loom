"""Route rows with known inverses so each adjoint writes its own output row."""

from __future__ import annotations

import torch
from torch import Tensor

from ..autograd import Function, FunctionCtx


def _inkling_gather(rows: Tensor, k: int) -> bool:
    # Keep the compiled shape-generic implementation on other hardware and
    # widths. These launches were selected on a GB200 at the Inkling EP16 shape.
    return (
        rows.is_cuda
        and k == 8
        and rows.size(1) == 4608
        and rows.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(rows.device)[0] == 10
    )


class PermuteRows(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, rows: Tensor, order: Tensor, inverse: Tensor
    ) -> Tensor:
        ctx.save_for_backward(inverse)
        return rows.index_select(0, order)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, None, None]:
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


def _sum_slots(grad: Tensor, inverse: Tensor, k: int) -> Tensor:
    return (
        grad.index_select(0, inverse)
        .reshape(-1, k, grad.size(-1))
        .sum(dim=1, dtype=torch.float32)
        .to(grad.dtype)
    )


_sum_slots_cuda = torch.compile(_sum_slots, fullgraph=True, dynamic=True)


class _DispatchRowsCtx(FunctionCtx):
    k: int


class DispatchRows(Function):
    @staticmethod
    def forward(
        ctx: _DispatchRowsCtx, rows: Tensor, tokens: Tensor, inverse: Tensor, k: int
    ) -> Tensor:
        ctx.save_for_backward(inverse)
        ctx.k = k
        return rows.index_select(0, tokens)

    @staticmethod
    def backward(
        ctx: _DispatchRowsCtx, grad: Tensor
    ) -> tuple[Tensor, None, None, None]:
        (inverse,) = ctx.saved_tensors
        if _inkling_gather(grad, ctx.k):
            from .routed_gather import gather_sum

            return gather_sum(grad, inverse, ctx.k), None, None, None
        op = _sum_slots_cuda if grad.is_cuda else _sum_slots
        return op(grad, inverse, ctx.k), None, None, None


def _weighted_sum(rows: Tensor, inverse: Tensor, scores: Tensor) -> Tensor:
    slots = rows.index_select(0, inverse).reshape(*scores.shape, rows.size(1))
    return (slots.float() * scores.float().unsqueeze(-1)).sum(dim=1).to(rows.dtype)


def _weighted_adjoint(
    grad: Tensor, rows: Tensor, order: Tensor, inverse: Tensor, scores: Tensor
) -> tuple[Tensor, Tensor]:
    # All operations on wide matrices use wire order. Only scalar dot-products
    # are permuted back to [tokens, top_k].
    dy = grad.index_select(0, order // scores.size(1)).float()
    weights = scores.flatten().index_select(0, order)
    drows = (dy * weights.float().unsqueeze(1)).to(rows.dtype)
    dots = (dy * rows.float()).sum(dim=1)
    dscores = dots.index_select(0, inverse).reshape_as(scores).to(scores.dtype)
    return drows, dscores


_combine_cuda = torch.compile(_weighted_sum, fullgraph=True, dynamic=True)
_dcombine_cuda = torch.compile(_weighted_adjoint, fullgraph=True, dynamic=True)


class CombineRows(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, rows: Tensor, order: Tensor, inverse: Tensor, scores: Tensor
    ) -> Tensor:
        ctx.save_for_backward(rows, order, inverse, scores)
        if _inkling_gather(rows, scores.size(1)):
            from .routed_gather import gather_sum

            return gather_sum(rows, inverse, scores.size(1), scores)
        op = _combine_cuda if rows.is_cuda else _weighted_sum
        return op(rows, inverse, scores)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, None, None, Tensor]:
        rows, order, inverse, scores = ctx.saved_tensors
        if _inkling_gather(rows, scores.size(1)):
            from .routed_gather import route_adjoint

            drows, dscores = route_adjoint(grad, rows, order, scores)
        else:
            op = _dcombine_cuda if rows.is_cuda else _weighted_adjoint
            drows, dscores = op(grad, rows, order, inverse, scores)
        return drows, None, None, dscores
