"""Manifold-constrained hyper-connections for parallel residual streams."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _fused(x: Tensor) -> bool:
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and x.shape[-2] == 4 and x.numel() > 0
    )


def hc_pre(x: Tensor, pre_mix: Tensor) -> Tensor:
    """Collapse the streams with one coefficient per stream and token."""
    if pre_mix.shape != x.shape[:-1]:
        raise ValueError("Expected one pre-mix coefficient per residual stream")
    if _fused(x):
        from loom.kernels.mhc import Collapse

        return Collapse.apply(x.contiguous(), pre_mix.contiguous())
    return (x.float() * pre_mix.unsqueeze(-1)).sum(-2).to(x.dtype)


def hc_read(
    x: Tensor,
    pre_mix: Tensor | None,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    norm_eps: float = 1e-20,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Collapse using the supplied gates, or this sublayer's own gates if None.

    Return the collapsed input, residual, next pre-mix, output gates and
    doubly stochastic residual matrix. The residual passes through the same
    autograd node so its gradient can be added while differentiating the read.
    """
    streams = x.size(-2)
    count = streams * (streams + 2)
    if (
        (pre_mix is not None and pre_mix.shape != x.shape[:-1])
        or fn.shape != (count, streams * x.size(-1))
        or scale.shape != (3,)
        or base.shape != (count,)
        or sinkhorn_iters < 1
    ):
        raise ValueError("Invalid mHC projection, coefficients or Sinkhorn iterations")
    if _fused(x) and not (
        fn.requires_grad or scale.requires_grad or base.requires_grad
    ):
        from loom.kernels.mhc import Read

        return Read.apply(
            x.contiguous(),
            pre_mix.contiguous() if pre_mix is not None else None,
            fn.float().contiguous(),
            scale.contiguous(),
            base.contiguous(),
            norm_eps,
            sinkhorn_iters,
            eps,
        )

    flat = x.flatten(-2).float()
    inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    logits = F.linear(flat, fn.float()) * inv
    parts = [streams, streams, streams**2]
    a, b, c = (
        value * gain + bias
        for value, gain, bias in zip(
            logits.split(parts, -1), scale.unbind(), base.split(parts), strict=True
        )
    )
    matrix = c.unflatten(-1, (streams, streams)).softmax(-1) + eps
    for i in range(sinkhorn_iters):
        if i:
            matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    pre = a.sigmoid() + eps
    hidden = hc_pre(x, pre if pre_mix is None else pre_mix)
    return hidden, x, pre, 2 * b.sigmoid(), matrix


def hc_post(update: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """Redistribute residual streams and add the gated sublayer output."""
    if (
        post.shape != residual.shape[:-1]
        or comb.shape != (*post.shape, residual.size(-2))
        or update.shape != (*residual.shape[:-2], residual.size(-1))
    ):
        raise ValueError("mHC update and coefficients must match the residual streams")
    if _fused(residual):
        from loom.kernels.mhc import Post

        return Post.apply(
            update.contiguous(),
            residual.contiguous(),
            post.contiguous(),
            comb.contiguous(),
        )
    mixed = comb.transpose(-1, -2) @ residual.float()
    return (post.unsqueeze(-1) * update.unsqueeze(-2) + mixed).to(update.dtype)
