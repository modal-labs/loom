"""Chunked vocabulary projection and selected log probabilities."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .autograd import Function, FunctionCtx
from .logprobs import _adjoint, _logprobs


class _HeadContext(
    FunctionCtx[
        Tensor | None,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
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
        low: Tensor | None,
        b: Tensor | None,
        ends: Tensor | None,
    ) -> Tensor:
        # A one-row tail can select GEMV with a different reduction order.
        # Keep this token on the same GEMM path as its packed counterpart.
        rows = inputs
        if inputs.size(0) == 1:
            rows = inputs.expand(2, -1).contiguous()
        logits = torch.mm(rows, weight.T, out_dtype=torch.float32)[: inputs.size(0)]
        if b is not None:
            from quack.gemm_interface import gemm_add_inplace

            assert low is not None and ends is not None
            # One FP32 vocabulary buffer, with grouped LoRA updates in place.
            if b.size(1) != weight.size(0):
                logits = F.pad(logits, (0, b.size(1) - weight.size(0)))
            gemm_add_inplace(
                low, b.mT, logits, cu_seqlens_m=F.pad(ends, (1, 0)), tuned=False
            )
            logits = logits[:, : weight.size(0)]
        if bias is not None:
            logits.add_(bias)
        out = logits.new_empty(labels.shape)
        labels = labels.contiguous()
        if labels.ndim == 1:
            labels = labels[:, None]
        with torch.cuda.device(inputs.device):
            stats = _logprobs(logits, labels, out, softcap=softcap)
        features = inputs if ctx.needs_input_grad[1] else None
        ctx.softcap = softcap
        ctx.save_for_backward(features, weight, logits, labels, stats, low, b, ends)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: _HeadContext, upstream: Tensor) -> tuple[Tensor | None, ...]:
        features, weight, logits, labels, stats, low, b, ends = ctx.saved_tensors
        # The adjoint kernel zeros any aligned vocabulary padding before the GEMMs.
        grad = weight.new_empty(
            (logits.size(0), b.size(1) if b is not None else weight.size(0))
        )
        with torch.cuda.device(logits.device):
            _adjoint(
                logits, labels, stats, upstream.contiguous(), grad, softcap=ctx.softcap
            )
        dlow = db = None
        if b is not None:
            assert low is not None
            dlow = F.grouped_mm(grad, b, offs=ends)
            db = F.grouped_mm(grad.T, low, offs=ends)
            grad = grad[:, : weight.size(0)]
        dx = grad @ weight
        dw = grad.T @ features if features is not None else None
        dbias = grad.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, dbias, None, None, dlow, db, None
