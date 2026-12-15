"""Add contiguous adapter deltas to their base rows in one streaming pass."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .autograd import Function, FunctionCtx


@triton.jit
def _add_lora_segments(
    base: tl.tensor,
    deltas: tl.tuple,
    sizes: tl.tuple,
    out: tl.tensor,
    SEGMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    block_start = tl.program_id(0).to(tl.int64) * BLOCK
    i = block_start + tl.arange(0, BLOCK)
    segment = tl.program_id(1)
    offset = tl.full((), 0, tl.int64)
    for j in tl.static_range(SEGMENTS):
        if segment == j:
            valid = i < sizes[j]
            a = tl.load(base + offset + i, mask=valid, other=0)
            b = tl.load(deltas[j] + i, mask=valid, other=0)
            tl.store(out + offset + i, a.to(tl.float32) + b.to(tl.float32), mask=valid)
        offset += sizes[j]


class _AddLoRASegmentsCtx(FunctionCtx):
    rows: tuple[int, ...]


class AddLoRASegments(Function):
    @staticmethod
    def forward(ctx: _AddLoRASegmentsCtx, base: Tensor, *deltas: Tensor) -> Tensor:
        ctx.rows = tuple(delta.size(0) for delta in deltas)
        sizes = tuple(delta.numel() for delta in deltas)
        out = torch.empty_like(base)
        block = 1024
        with torch.cuda.device(base.device):
            _add_lora_segments[(triton.cdiv(max(sizes), block), len(deltas))](
                base, deltas, sizes, out, len(deltas), block
            )
        return out

    @staticmethod
    def backward(ctx: _AddLoRASegmentsCtx, grad: Tensor) -> tuple[Tensor, ...]:
        # The base receives dY directly. Each adapter receives its original rows.
        rows = grad.reshape(-1, grad.size(-1))
        return grad, *rows.split(ctx.rows, dim=0)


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
