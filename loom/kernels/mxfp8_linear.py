"""Blackwell MXFP8 dense training with 32×32 weights and bidirectional activations."""

from __future__ import annotations

import torch
from torch import Tensor

from ..hardware import training_gpu_family
from .autograd import Function, FunctionCtx
from .blockscaled import MXFP8Buffers, convert
from .blockscaled.mxfp8 import activation_parts, operand
from .rounding import RoundingKey


class _LinearCtx(
    FunctionCtx[Tensor | None, Tensor | None, Tensor | None, Tensor | None]
):
    weight_dtype: torch.dtype
    grad_key: RoundingKey | None


class _Linear(Function):
    @staticmethod
    def forward(
        ctx: _LinearCtx, x: Tensor, weight: Tensor, grad_key: RoundingKey | None
    ) -> Tensor:
        from .quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        with torch.cuda.device(x.device):
            qw, sw, st = convert(
                weight, MXFP8Buffers.empty(weight.shape, weight.device, adjoint=need_dx)
            )
            qx, sx, vx, sv = activation_parts(x, None, True, need_dw)
            assert qx is not None and sx is not None
            y = gemm(operand(qx, sx, -1), operand(qw[0].T, sw, -2), tuned=False)
        ctx.weight_dtype = weight.dtype
        ctx.grad_key = grad_key
        ctx.save_for_backward(qw if need_dx else None, st, vx, sv)
        # Trim the padded rows without returning a view from a custom Function.
        return y.resize_(x.size(0), weight.size(0))

    @staticmethod
    def backward(
        ctx: _LinearCtx, dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        from .quack import gemm

        qw, st, vx, sv = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx = dw = None
        with torch.cuda.device(dy.device):
            qy, sy, vy, ys = activation_parts(dy, None, need_dx, need_dw, ctx.grad_key)
            if need_dx:
                assert qy is not None and sy is not None
                assert qw is not None and st is not None
                dx = gemm(operand(qy, sy, -1), operand(qw[0], st, -2), tuned=False)[
                    : dy.size(0)
                ]
            if need_dw:
                assert vy is not None and ys is not None
                assert vx is not None and sv is not None
                dw = gemm(
                    operand(vy.T, ys, -1),
                    operand(vx, sv, -2),
                    out_dtype=ctx.weight_dtype,
                    tuned=False,
                )
        return dx, dw, None


def mxfp8_linear(
    input: Tensor, weight: Tensor, *, grad_key: RoundingKey | None = None
) -> Tensor:
    """Project BF16 rows using a trainable BF16 or FP32 [out, in] weight.

    A rounding key enables independent stochastic rounding of dY for dX and dW.
    Token counts may be ragged. Padded rows contribute zero to dW.
    """
    if (
        weight.ndim != 2
        or input.ndim == 0
        or input.size(-1) != weight.size(1)
        or any(d < 1 or d % 32 for d in weight.shape)
    ):
        raise ValueError("MXFP8 linear needs matching widths divisible by 32")
    if input.dtype != torch.bfloat16 or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MXFP8 linear needs BF16 input and BF16 or FP32 weight")
    if (
        input.device != weight.device
        or training_gpu_family(input.device) != "blackwell"
    ):
        raise ValueError("MXFP8 linear requires a shared Blackwell GPU")
    if not input.numel():
        return torch.nn.functional.linear(input, weight.to(input.dtype))
    if not torch.is_grad_enabled():
        # FunctionCtx.needs_input_grad only checks requires_grad on its inputs.
        input, weight = input.detach(), weight.detach()
    y = _Linear.apply(input.reshape(-1, weight.size(1)), weight, grad_key)
    return y.reshape(*input.shape[:-1], weight.size(0))
