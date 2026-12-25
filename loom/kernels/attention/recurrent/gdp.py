"""Local WY replay for gated delta products on the FLA fallback."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from ...autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


@lru_cache(maxsize=64)
def _chunks(
    cu: torch.LongTensor, cpu: torch.LongTensor, updates: int
) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
    """Reuse both FLA layouts across layers sharing a set of document offsets."""
    from fla.ops.utils.index import prepare_chunk_indices

    expanded = cast(torch.LongTensor, cu * updates)
    tokens = prepare_chunk_indices(cu, 64, cu_seqlens_cpu=cpu)
    steps = prepare_chunk_indices(
        expanded, 64, cu_seqlens_cpu=cast(torch.LongTensor, cpu * updates)
    )
    return expanded, cast(torch.LongTensor, tokens), cast(torch.LongTensor, steps)


def _normalize(x: Tensor) -> tuple[Tensor, Tensor]:
    from fla.modules.norm.l2norm import l2norm_fwd

    normalize = cast(Callable[[Tensor], tuple[Tensor, Tensor]], l2norm_fwd)
    return normalize(x.contiguous())


def _triangular(
    k: Tensor,
    decay: Tensor,
    beta: Tensor,
    expanded: torch.LongTensor,
    steps: torch.LongTensor,
) -> Tensor:
    from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from fla.ops.utils import solve_tril

    a = cast(Callable[..., Tensor], chunk_scaled_dot_kkt_fwd)(
        k=k,
        g=decay,
        beta=beta,
        cu_seqlens=expanded,
        chunk_indices=steps,
        output_dtype=torch.float32,
    )
    solve = cast(Callable[..., Tensor], solve_tril)
    return solve(A=a, cu_seqlens=expanded, chunk_indices=steps, output_dtype=k.dtype)


class _GDPContext(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        torch.LongTensor,
        torch.LongTensor,
        torch.LongTensor,
    ]
):
    context: FLACPContext | None
    updates: int
    scale: float


class GDP(Function):
    """Replay local WY factors without repeating the FP32 state exchange."""

    @staticmethod
    def forward(
        ctx: _GDPContext,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        updates: int,
        cu: torch.LongTensor,
        cpu: torch.LongTensor,
        context: FLACPContext | None,
        pre: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        from fla.ops.gated_delta_product.chunk_fwd import chunk_gated_delta_product_fwd

        q, _ = _normalize(q)
        k, _ = _normalize(k)
        v = v.contiguous()
        scale = k.size(-1) ** -0.5
        expanded, tokens, steps = _chunks(cu, cpu, updates)
        ctx.context = context
        ctx.updates, ctx.scale = updates, scale

        _, decay, out, _, _, initial = chunk_gated_delta_product_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens=cu,
            num_householder=updates,
            chunk_indices=tokens,
            chunk_indices_dp=steps,
            cp_context=context,
        )
        # SiLU already holds the preactivations. Reuse them for the local solve.
        ctx.save_for_backward(*pre, decay, beta, initial, cu, expanded, steps)
        return out.to(q)

    @staticmethod
    def backward(ctx: _GDPContext, do: Tensor) -> tuple[Tensor | None, ...]:
        from fla.modules.norm.l2norm import l2norm_bwd
        from fla.ops.gated_delta_product.chunk_bwd import chunk_gated_delta_product_bwd

        q, k, v, decay, beta, initial, cu, expanded, steps = ctx.saved_tensors
        q, q_rstd = _normalize(F.silu(q))
        k, k_rstd = _normalize(F.silu(k))
        v = F.silu(v).contiguous()
        a = _triangular(k, decay, beta, expanded, steps)
        dq, dk, dv, db, dg, _ = chunk_gated_delta_product_bwd(
            q,
            k,
            v,
            decay,
            beta,
            a,
            ctx.scale,
            ctx.updates,
            initial,
            do.contiguous(),
            dht=None,
            cu_seqlens=cu,
            chunk_indices_dp=steps,
            cp_context=ctx.context,
        )
        grad = cast(Callable[[Tensor, Tensor, Tensor], Tensor], l2norm_bwd)
        dq = grad(q, q_rstd, dq)
        dk = grad(k, k_rstd, dk)
        return (dq.to(q), dk.to(k), dv.to(v), dg, db.to(beta)) + (None,) * 5
