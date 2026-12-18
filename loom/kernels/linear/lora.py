"""Shared LoRA projections with a fixed forward and deterministic weight reduction."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..autograd import Function, FunctionCtx


def weight_gradient(grad: Tensor, x: Tensor) -> Tensor:
    """Reduce token rows in FP32, allowing cuBLAS to parallelize long reductions."""
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return grad.T @ x

    # A skinny LoRA factor may have fewer output tiles than SMs. Its gradient
    # only has to replay for the same pack. Keep the forward policy in force
    # everywhere else, including any checkpoint recomputation during backward.
    matmul = torch.backends.cuda.matmul
    previous = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return grad.T @ x
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


type NormReplay = tuple[Tensor, Callable[[Tensor], Tensor]]


class _LinearContext(FunctionCtx[Tensor, Tensor]):
    normalize: Callable[[Tensor], Tensor] | None


class _LoRALinear(Function):
    """Use the normal input edge for dX. Only dW needs to replay normalization."""

    @staticmethod
    def forward(
        ctx: _LinearContext, x: Tensor, weight: Tensor, replay: NormReplay | None
    ) -> Tensor:
        saved, ctx.normalize = (x, None) if replay is None else replay
        ctx.save_for_backward(saved, weight)
        return F.linear(x, weight)

    @staticmethod
    def backward(
        ctx: _LinearContext, grad: Tensor
    ) -> tuple[Tensor | None, Tensor, None]:
        x, weight = ctx.saved_tensors
        if ctx.normalize is not None:
            x = ctx.normalize(x)
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        dw = weight_gradient(
            grad.reshape(-1, weight.size(0)), x.reshape(-1, weight.size(1))
        )
        return dx, dw, None


def lora_linear(
    x: Tensor, weight: Tensor, *, replay: NormReplay | None = None
) -> Tensor:
    if replay is not None or (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.requires_grad
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        return _LoRALinear.apply(x, weight, replay)
    return F.linear(x, weight)
