"""Expert-sorted linear projections and their weight and input gradients."""

import torch
from torch import Tensor
from torch.nn import functional as F

from ...tracing import adapter_range
from ..autograd import Function, FunctionCtx


def split_mm(rows: Tensor, bank: Tensor, *, offs: Tensor) -> Tensor:
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([part @ matrix for part, matrix in zip(parts, bank, strict=True)])


class _GroupedCtx(FunctionCtx[Tensor | None, Tensor, Tensor]):
    pass


class _GroupedLinear(Function):
    @staticmethod
    def forward(
        ctx: _GroupedCtx,
        x: Tensor,
        weights: Tensor,
        ends: Tensor,
    ) -> Tensor:
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weights, ends)
        return F.grouped_mm(x, weights.transpose(1, 2), offs=ends)

    @staticmethod
    def backward(
        ctx: _GroupedCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        # A sliced/interleaved caller can supply a non-GEMM-compatible stride.
        x, weights, ends = ctx.saved_tensors
        grad = grad.contiguous()
        with adapter_range("expert_grouped_backward"):
            dx = (
                F.grouped_mm(grad, weights, offs=ends)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = F.grouped_mm(grad.T, x, offs=ends) if x is not None else None
        return dx, dw, None


def grouped_linear(
    x: Tensor, weights: Tensor, ends: Tensor, *, use_cute: bool = False
) -> Tensor:
    """Apply [expert, out, in] to sorted rows; never gather a matrix per row."""
    w = weights.to(x.dtype)
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        # Grouped BF16 GEMMs require 16-byte aligned strides. Pad odd ranks
        # inside the operation; the registered parameters retain their real rank.
        outputs = w.size(1)
        pad_in, pad_out = (-w.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_in, 0, pad_out))
        if pad_in:
            x = F.pad(x, (0, pad_in))
        if use_cute and torch.cuda.get_device_capability(x.device)[0] == 10:
            from .cute_mlp import _FactorProjection

            return _FactorProjection.apply(
                x.contiguous(), w.contiguous(), F.pad(ends, (1, 0))
            )[:, :outputs]
        return _GroupedLinear.apply(x.contiguous(), w.contiguous(), ends)[:, :outputs]
    return split_mm(x, w.transpose(1, 2), offs=ends)
