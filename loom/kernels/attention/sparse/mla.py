"""Sparse attention over a shared key/value latent, with one sink per head."""

from __future__ import annotations

import torch
from torch import Tensor

from ...autograd import Function, FunctionCtx
from .attention import sparse_attention
from .latent_rope import latent_rope


def _project(
    x: Tensor, weight: Tensor, rotary: Tensor | None, *, inverse: bool = False
) -> Tensor:
    # Keep token-major layout on both sides of the batched GEMM. Writing
    # head-major output and transposing back would copy [T,H,512] twice.
    heads, width, out = weight.shape
    tail = x.size(-1) - width
    y = x.new_empty((x.size(0), heads, out + tail))
    torch.bmm(x[..., :width].transpose(0, 1), weight, out=y[..., :out].transpose(0, 1))
    if tail:
        extra = x[..., width:]
        if rotary is not None:
            extra = latent_rope(extra, rotary, inverse=inverse)
        y[..., out:].copy_(extra)
    return y


class _ProjectHeads(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor | None, Tensor | None],
        x: Tensor,
        weight: Tensor,
        rotary: Tensor | None,
    ) -> Tensor:
        ctx.save_for_backward(weight, x if weight.requires_grad else None, rotary)
        return _project(x, weight, rotary)

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor | None, Tensor | None], dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        weight, x, rotary = ctx.saved_tensors
        dw = None
        if x is not None:
            dw = torch.bmm(
                x[..., : weight.size(1)].permute(1, 2, 0),
                dy[..., : weight.size(2)].transpose(0, 1),
            )
        dx = (
            _project(dy, weight.mT, rotary, inverse=True)
            if ctx.needs_input_grad[0]
            else None
        )
        return dx, dw, None


def project_heads(x: Tensor, weight: Tensor, rotary: Tensor | None = None) -> Tensor:
    """Project [T,H,I+R] by [H,I,O] and optionally rotate the R extra channels."""
    return _ProjectHeads.apply(x, weight, rotary)


def sparse_mla(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    sinks: Tensor,
    scale: float,
    *,
    unique: bool = False,
) -> Tensor:
    """Attend from [T,H,D] queries to a shared [S,D] key/value latent.

    Values are the first 512 latent channels. FP32 sink logits participate
    only in normalization. Set unique=True when each row contains a valid
    ID at most once, as guaranteed by the indexer.
    """
    if kv.size(-1) != q.size(-1):
        raise ValueError("Expected a shared KV latent of the same width as Q")
    return sparse_attention(q, kv, indices, sinks, scale, unique=unique)
