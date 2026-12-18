"""Context-parallel gated delta products with exact FP32 state handoff."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .gdp_backward import fla_kernel, gdp_backward
from .recurrent import handoff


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


class _GDPContext(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        Tensor,
    ]
):
    group: dist.ProcessGroup
    updates: int
    scale: float


class ParallelGDP(Function):
    """Run the state-dependent part of FLA's forward in document order."""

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
        group: dist.ProcessGroup,
    ) -> Tensor:
        from fla.modules.norm.l2norm import l2norm_fwd
        from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
        from fla.ops.gated_delta_product.chunk_fwd_h import (
            chunk_gated_delta_product_fwd_h,
        )
        from fla.ops.gated_delta_product.chunk_fwd_o import (
            chunk_gated_delta_product_fwd_o,
        )
        from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
        from fla.ops.utils import chunk_local_cumsum, solve_tril
        from fla.ops.utils.constant import RCP_LN2

        normalize = cast(Callable[[Tensor], tuple[Tensor, Tensor]], l2norm_fwd)
        q, q_rstd = normalize(q.contiguous())
        k, k_rstd = normalize(k.contiguous())
        v = v.contiguous()
        scale = k.size(-1) ** -0.5
        expanded, tokens, steps = _chunks(cu, cpu, updates)

        # The state decays on the first update of each token. Outputs use
        # token chunks, whereas WY factorization uses 64 individual updates.
        decay = g.new_zeros(*g.shape[:2], updates, g.size(2))
        decay[:, :, 0] = g
        cumsum = cast(Callable[..., Tensor], chunk_local_cumsum)
        decay = cumsum(
            g=decay.flatten(1, 2),
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=expanded,
            chunk_indices=steps,
            output_dtype=torch.float32,
        )
        g = cumsum(
            g=g,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=cu,
            chunk_indices=tokens,
            output_dtype=torch.float32,
        )
        a = fla_kernel(chunk_scaled_dot_kkt_fwd)(
            k=k,
            g=decay,
            beta=beta,
            cu_seqlens=expanded,
            chunk_indices=steps,
            output_dtype=torch.float32,
        )
        solve = cast(Callable[..., Tensor], solve_tril)
        a = solve(A=a, cu_seqlens=expanded, chunk_indices=steps, output_dtype=k.dtype)
        w, u = fla_kernel(chunk_gated_delta_rule_fwd_wy)(
            k=k, v=v, beta=beta, A=a, g=decay, cu_seqlens=expanded, chunk_indices=steps
        )

        def scan(initial: Tensor | None) -> tuple[tuple[Tensor, Tensor], Tensor | None]:
            h, values, final = chunk_gated_delta_product_fwd_h(
                k=k,
                w=w,
                u=u,
                g=decay,
                initial_state=initial,
                output_final_state=group.rank() + 1 < group.size(),
                cu_seqlens=expanded,
                num_householder=updates,
                chunk_indices=tokens,
            )
            assert values is not None
            return (h, values), final

        shape = (len(cu) - 1, v.size(2), k.size(-1), v.size(-1))
        ((h, values), _), initial = handoff(group, shape, q.device, scan)
        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, decay, beta, a, initial, expanded, steps
        )
        ctx.group, ctx.updates, ctx.scale = group, updates, scale
        return chunk_gated_delta_product_fwd_o(
            q=q,
            k=k,
            v=values,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=cu,
            num_householder=updates,
            chunk_indices=tokens,
        )

    @staticmethod
    def backward(
        ctx: _GDPContext, do: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, None, None, None, None]:
        from fla.modules.norm.l2norm import l2norm_bwd

        q, q_rstd, k, k_rstd, v, g, beta, a, initial, expanded, steps = (
            ctx.saved_tensors
        )
        dq, dk, dv, db, dg = gdp_backward(
            q,
            k,
            v,
            g,
            beta,
            a,
            ctx.scale,
            ctx.updates,
            initial,
            do.contiguous(),
            expanded,
            steps,
            ctx.group,
        )
        grad = cast(Callable[[Tensor, Tensor, Tensor], Tensor], l2norm_bwd)
        dq = grad(q, q_rstd, dq)
        dk = grad(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), dg, db.to(beta), None, None, None, None
