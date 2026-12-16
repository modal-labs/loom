"""Chunked vocabulary projection and selected log probabilities."""

from __future__ import annotations

import torch
from torch import Tensor

from .autograd import Function, FunctionCtx
from .logprobs import _adjoint, _logprobs


class _HeadContext(FunctionCtx[Tensor | None, Tensor, Tensor, Tensor, Tensor]):
    softcap: float | None


class HeadLogprobs(Function):
    """Project to FP32 logits and differentiate only the trainable columns."""

    @staticmethod
    def forward(
        ctx: _HeadContext,
        inputs: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        labels: Tensor,
        softcap: float | None,
        packed: Tensor | None,
    ) -> Tensor:
        # Plain heads use X and W. LoRA uses [X, X @ A.T] and a detached
        # [W, B] pack, with B as the weight that receives the gradient.
        projection = weight if packed is None else packed
        logits = torch.mm(inputs, projection.T, out_dtype=torch.float32)[
            :, : weight.size(0)
        ]
        if bias is not None:
            logits.add_(bias)
        out = logits.new_empty(labels.shape)
        labels = labels.contiguous()
        if labels.ndim == 1:
            labels = labels[:, None]
        with torch.cuda.device(inputs.device):
            stats = _logprobs(logits, labels, out, softcap=softcap)
        features = inputs[:, -weight.size(1) :] if ctx.needs_input_grad[1] else None
        ctx.softcap = softcap
        ctx.save_for_backward(features, projection, logits, labels, stats)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: _HeadContext, upstream: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor | None, None, None, None]:
        features, projection, logits, labels, stats = ctx.saved_tensors
        # The adjoint kernel zeros any aligned vocabulary padding before the GEMMs.
        grad = projection.new_empty((logits.size(0), projection.size(0)))
        with torch.cuda.device(logits.device):
            _adjoint(
                logits, labels, stats, upstream.contiguous(), grad, softcap=ctx.softcap
            )
        dx = grad @ projection
        dw = (grad.T @ features)[: logits.size(1)] if features is not None else None
        dbias = grad.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, dbias, None, None, None
