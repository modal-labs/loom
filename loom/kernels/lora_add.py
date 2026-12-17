"""Add contiguous LoRA updates to a fresh projection."""

from __future__ import annotations

from torch import Tensor

from .autograd import Function, FunctionCtx


class _ProjectionCtx(FunctionCtx):
    widths: tuple[int, ...]


class AddLoRASegments(Function):
    """Accumulate independently sized LoRA updates into a base projection.

    Writing directly into the fresh output avoids materializing wide B deltas.
    The adjoint splits dY once, avoiding a CopySlices backward for each write.
    """

    @staticmethod
    def forward(
        ctx: _ProjectionCtx,
        out: Tensor,
        widths: tuple[int, ...],
        *factors: Tensor,
    ) -> Tensor:
        ctx.widths = widths
        ctx.save_for_backward(*factors)
        ctx.mark_dirty(out)
        n = len(widths)
        for part, low, b in zip(
            out.split(widths), factors[:n], factors[n:], strict=True
        ):
            if low.size(1):
                part.addmm_(low, b.T)
        return out

    @staticmethod
    def backward(ctx: _ProjectionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        factors = ctx.saved_tensors
        n = len(ctx.widths)
        parts = grad.split(ctx.widths)
        dlows = [dy @ b for dy, b in zip(parts, factors[n:], strict=True)]
        db = [dy.T @ low for dy, low in zip(parts, factors[:n], strict=True)]
        return grad, None, *dlows, *db
