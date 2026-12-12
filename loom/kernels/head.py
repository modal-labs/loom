"""Chunked vocabulary projection and hard-target log probabilities."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import FunctionCtx
from torch.nn import functional as F

from .logprobs import _adjoint, _logprobs


class CombinedLogprobs(torch.autograd.Function):
    """One BF16 projection to FP32 logits. Never form the frozen weight gradient."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        z: Tensor,
        packed: Tensor,
        b: Tensor,
        labels: Tensor,
    ) -> Tensor:
        # z = x @ A.T. The detached packed weight contains [W, B], with b
        # supplying the trainable edge without differentiating through the pack.
        inputs = torch.cat((x, z), dim=1) if z.size(1) else x
        logits = torch.mm(inputs, packed.T, out_dtype=torch.float32)
        out = logits.new_empty(x.size(0))
        labels = labels.view(-1, 1)
        stats = _logprobs(logits, labels, out)
        ctx.save_for_backward(z, packed, logits, labels, stats)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: FunctionCtx, upstream: Tensor
    ) -> tuple[Tensor, Tensor | None, None, Tensor | None, None]:
        z, packed, logits, labels, stats = ctx.saved_tensors
        grad = torch.empty_like(logits, dtype=torch.bfloat16)
        _adjoint(logits, labels, stats, upstream.contiguous(), grad)
        dxz = grad @ packed
        rank = z.size(1)
        if not rank:
            return dxz, None, None, None, None
        db = grad.T @ z if ctx.needs_input_grad[3] else None
        return dxz[:, :-rank], dxz[:, -rank:], None, db, None


@triton.jit
def _scale_adjoint(
    adjoint: tl.tensor,
    row_grad: tl.tensor,
    out: tl.tensor,
    size: tl.tensor,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(adjoint + i, i < size, other=0.0).to(tl.float32)
    g = tl.load(row_grad + i // width, i < size, other=0.0).to(tl.float32)
    tl.store(out + i, a * g, i < size)


class _FrozenHeadLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        states: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        labels: Tensor,
        chunk_size: int,
        need_grad: bool,
    ) -> Tensor:
        n, width = states.shape
        values = torch.empty(n, dtype=torch.float32, device=states.device)
        if need_grad:
            adjoint = torch.empty((n, width), device=states.device, dtype=states.dtype)
        # The logit workspace changes in-place into dlogp/dlogits. The only saved
        # training tensor has hidden width, independent of vocabulary size.
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            logits = F.linear(states[start:stop], weight, bias)
            chunk_labels = labels[start:stop, None]
            stats = _logprobs(logits, chunk_labels, values[start:stop])
            if need_grad:
                _adjoint(logits, chunk_labels, stats, None, logits)
                torch.mm(logits, weight, out=adjoint[start:stop])
            del logits
        if need_grad:
            ctx.save_for_backward(adjoint)
        return values

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, None, None, None, None, None]:
        (adjoint,) = ctx.saved_tensors
        out = torch.empty_like(adjoint)
        _scale_adjoint[(triton.cdiv(out.numel(), 512),)](
            adjoint, grad.contiguous(), out, out.numel(), out.size(1), BLOCK=512
        )
        return out, None, None, None, None, None


def frozen_target_logprobs(
    hidden: Tensor,
    lm_head: torch.nn.Linear,
    input_ids: Tensor,
    chunk_size: int,
    *,
    target_ids: Tensor | None = None,
) -> Tensor:
    """Return next-token log probabilities for a frozen classifier on CUDA.

    The hidden adjoint is row-local. Moving its projection into forward saves a
    classifier replay during first-order backward. The upstream weight is then
    applied after the low-precision adjoint GEMM, changing the rounding order.
    """
    if type(lm_head) is not torch.nn.Linear or any(
        p.requires_grad for p in lm_head.parameters()
    ):
        raise ValueError("The fused LM head requires a frozen linear classifier")
    if not hidden.is_cuda or hidden.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("The fused LM head requires BF16 or FP16 CUDA activations")
    if chunk_size < 1:
        raise ValueError("Fused head chunk size must be positive")
    labels = (input_ids[:, 1:] if target_ids is None else target_ids).contiguous()
    vocab = lm_head.out_features
    torch._assert_async(
        ((labels == -100) | ((labels >= 0) & (labels < vocab))).all(),
        "Invalid target for the LM head",
    )
    states = (hidden[:, :-1] if target_ids is None else hidden).reshape(
        -1, hidden.size(-1)
    )
    return _FrozenHeadLogprobs.apply(
        states,
        lm_head.weight,
        lm_head.bias,
        labels.view(-1),
        chunk_size,
        torch.is_grad_enabled() and states.requires_grad,
    ).view_as(labels)
