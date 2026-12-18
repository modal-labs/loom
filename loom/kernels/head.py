"""Vocabulary projection and optional selected log probabilities."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .autograd import Function, FunctionCtx
from .grouped_linear import grouped_weight_gradient
from .logprobs import _adjoint, _logprobs
from .lora import weight_gradient


class _HeadContext(
    FunctionCtx[
        Tensor | None,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
    softcap: float | None
    logit_scale: float
    use_quack: bool


class HeadLogprobs(Function):
    """Project to FP32 logits and differentiate only the trainable columns."""

    @staticmethod
    def forward(
        ctx: _HeadContext,
        inputs: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        labels: Tensor | None,
        softcap: float | None,
        logit_scale: float,
        low: Tensor | None,
        b: Tensor | None,
        ends: Tensor | None,
    ) -> Tensor:
        # cuBLAS can change its reduction order with the row count, even
        # without split-K. Keep the vocabulary stride aligned for both GEMMs.
        vocab = weight.size(0)
        ctx.use_quack = bool(
            torch.cuda.get_device_capability(inputs.device)[0] >= 9
            and inputs.size(1) % 8 == 0
            and inputs.is_contiguous()
            and weight.is_contiguous()
            and inputs.storage_offset() % 8 == weight.storage_offset() % 8 == 0
        )
        if ctx.use_quack:
            from quack.gemm_interface import gemm

            logits = inputs.new_empty(
                (inputs.size(0), vocab + (-vocab % 8)), dtype=torch.float32
            )
            gemm(inputs, weight.T, out=logits[:, :vocab], tuned=False)
        else:
            logits = torch.mm(inputs, weight.T, out_dtype=torch.float32)
            if b is not None and b.size(1) != vocab:
                logits = F.pad(logits, (0, b.size(1) - vocab))
        if b is not None:
            from quack.gemm_interface import gemm_add_inplace

            assert low is not None and ends is not None
            gemm_add_inplace(
                low, b.mT, logits, cu_seqlens_m=F.pad(ends, (1, 0)), tuned=False
            )
        logits = logits[:, :vocab]
        if bias is not None:
            logits.add_(bias)
        features = inputs if ctx.needs_input_grad[1] else None
        if labels is None:
            # A caller consuming full logits supplies their adjoint directly.
            ctx.save_for_backward(features, weight, None, None, None, low, b, ends)
            return logits
        out = logits.new_empty(labels.shape)
        labels = labels.contiguous()
        if labels.ndim == 1:
            labels = labels[:, None]
        with torch.cuda.device(inputs.device):
            stats = _logprobs(
                logits, labels, out, softcap=softcap, logit_scale=logit_scale
            )
        ctx.softcap = softcap
        ctx.logit_scale = logit_scale
        ctx.save_for_backward(features, weight, logits, labels, stats, low, b, ends)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: _HeadContext, upstream: Tensor) -> tuple[Tensor | None, ...]:
        features, weight, logits, labels, stats, low, b, ends = ctx.saved_tensors
        if logits is None:
            grad = upstream.to(weight.dtype).contiguous()
            # Match the zero-padded stride produced by the adjoint kernel.
            if (ctx.use_quack or b is not None) and (pad := -grad.size(1) % 8):
                grad = F.pad(grad, (0, pad))
        else:
            assert labels is not None and stats is not None
            grad = weight.new_empty((logits.size(0), logits.stride(0)))
            with torch.cuda.device(logits.device):
                _adjoint(
                    logits,
                    labels,
                    stats,
                    upstream.contiguous(),
                    grad,
                    softcap=ctx.softcap,
                    logit_scale=ctx.logit_scale,
                )
        dlow = db = None
        if b is not None:
            assert low is not None and ends is not None
            if len(b) == 1 and not torch.is_autocast_enabled("cuda"):
                # Even a one-row tail reduces the entire vocabulary for dlow.
                dlow = weight_gradient(grad.T, b[0])
            else:
                dlow = F.grouped_mm(grad, b, offs=ends)
            db = grouped_weight_gradient(grad, low, ends)
        grad = grad[:, : weight.size(0)]
        if ctx.use_quack and weight.size(0) % 8:
            # cuBLASLt may reject a one-row gradient with an unaligned K.
            from .quack import gemm

            dx = gemm(grad, weight, tuned=False)
        else:
            dx = grad @ weight
        dw = grad.T @ features if features is not None else None
        dbias = grad.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, dbias, None, None, None, dlow, db, None
