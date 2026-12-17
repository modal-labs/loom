"""Project a frozen weight with contiguous LoRA updates."""

from __future__ import annotations

from torch import Tensor

from .autograd import Function, FunctionCtx


class _ProjectionCtx(FunctionCtx):
    widths: tuple[int, ...]


class ProjectLoRASegments(Function):
    """One frozen projection with independently sized, contiguous LoRA updates.

    Writing directly into the fresh output avoids materializing wide B deltas.
    The adjoint splits dY once, avoiding a CopySlices backward for each write.
    """

    @staticmethod
    def forward(
        ctx: _ProjectionCtx,
        rows: Tensor,
        weight: Tensor,
        widths: tuple[int, ...],
        *factors: Tensor,
    ) -> Tensor:
        ctx.widths = widths
        ctx.save_for_backward(weight, *factors)
        out = rows @ weight.T
        n = len(widths)
        for part, low, b in zip(
            out.split(widths), factors[:n], factors[n:], strict=True
        ):
            if low.size(1):
                part.addmm_(low, b.T)
        return out

    @staticmethod
    def backward(ctx: _ProjectionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        weight, *factors = ctx.saved_tensors
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        n = len(ctx.widths)
        parts = grad.split(ctx.widths)
        dlows = [dy @ b for dy, b in zip(parts, factors[n:], strict=True)]
        db = [dy.T @ low for dy, low in zip(parts, factors[:n], strict=True)]
        return dx, None, None, *dlows, *db
