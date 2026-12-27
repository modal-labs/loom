"""Route rows with known inverses so each adjoint writes its own output row."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from ...autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from ....numerics import DType
    from ..peer.native import NativePeerPlan


class ExpertOutputNorm(NamedTuple):
    """Apply the expert's RMSNorm before weighting its contribution to the token."""

    weight: Tensor
    eps: float

    def __call__(self, outputs: Tensor, ends: Tensor) -> Tensor:
        if self.weight.shape != (ends.numel(), outputs.size(1)) or not (
            self.weight.device == ends.device == outputs.device
        ):
            raise ValueError(
                "expected one scale vector per expert on the output device"
            )
        rows = torch.arange(outputs.size(0), device=ends.device, dtype=ends.dtype)
        experts = torch.searchsorted(ends, rows, right=True)
        if (
            outputs.is_cuda
            and outputs.dtype == torch.bfloat16
            and outputs.numel()
            and not self.weight.requires_grad
        ):
            from ..output_norm import FrozenExpertNorm

            # searchsorted returns the bank size for any unassigned tail rows.
            torch._assert_async(ends[-1] == outputs.size(0), "unassigned expert rows")
            return FrozenExpertNorm.apply(
                outputs.contiguous(), self.weight.contiguous(), experts, self.eps
            )
        norm = torch.nn.functional.rms_norm(
            outputs.float(), (outputs.size(1),), eps=self.eps
        )
        return (norm * self.weight.index_select(0, experts)).to(outputs.dtype)


class ExpertRoutes(NamedTuple):
    """Map tokens to expert rows and weight their return in top-k order."""

    source: Tensor
    dest: Tensor
    scores: Tensor
    peer: NativePeerPlan | None = None

    @property
    def topk(self) -> int:
        return self.scores.size(1)

    def checkpoint(self, save: DType | None) -> bool:
        """Keep source tokens for weight gradients when a second gather is worthwhile."""
        if self.peer is not None:
            return self.peer.regather_inputs
        return self.topk > 1 and save is not None


def _sum_slots(
    rows: Tensor, inverse: Tensor, k: int, scores: Tensor | None = None
) -> Tensor:
    if rows.is_cuda:
        from .gather import gather_sum

        return gather_sum(rows, inverse, k, scores)
    terms = rows.index_select(0, inverse).view(-1, k, rows.size(1)).float()
    if scores is not None:
        terms = terms * scores.float().unsqueeze(-1)
    out = terms.new_zeros((terms.size(0), rows.size(1)))
    for term in terms.unbind(dim=1):
        out.add_(term)
    return out.to(rows.dtype)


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
        return _sum_slots(grad, inverse, ctx.k), None, None, None


def _weighted_adjoint(
    grad: Tensor,
    rows: Tensor | None,
    order: Tensor,
    inverse: Tensor | None,
    scores: Tensor,
) -> tuple[Tensor, Tensor | None]:
    # All operations on wide matrices use wire order. Only scalar dot-products
    # are permuted back to [tokens, top_k].
    dy = grad.index_select(0, order // scores.size(1)).float()
    weights = scores.flatten().index_select(0, order)
    drows = (dy * weights.float().unsqueeze(1)).to(grad.dtype)
    if rows is None:
        return drows, None
    assert inverse is not None
    dots = (dy * rows.float()).sum(dim=1)
    dscores = dots.index_select(0, inverse).reshape_as(scores).to(scores.dtype)
    return drows, dscores


type _CombineCtx = FunctionCtx[Tensor | None, Tensor, Tensor | None, Tensor]


class CombineRows(Function):
    @staticmethod
    def forward(
        ctx: _CombineCtx, rows: Tensor, order: Tensor, inverse: Tensor, scores: Tensor
    ) -> Tensor:
        need_scores = ctx.needs_input_grad[3]
        ctx.save_for_backward(
            rows if need_scores else None,
            order,
            inverse if need_scores and not rows.is_cuda else None,
            scores,
        )
        return _sum_slots(rows, inverse, scores.size(1), scores)

    @staticmethod
    def backward(
        ctx: _CombineCtx, grad: Tensor
    ) -> tuple[Tensor, None, None, Tensor | None]:
        rows, order, inverse, scores = ctx.saved_tensors
        if grad.is_cuda:
            from .gather import route_adjoint

            drows, dscores = route_adjoint(grad, rows, order, scores)
        else:
            drows, dscores = _weighted_adjoint(grad, rows, order, inverse, scores)
        return drows, None, None, dscores
