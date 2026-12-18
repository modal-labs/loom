"""Parallel context-shard adjoints for packed gated delta products."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor

from .recurrent import packed_terminal_gradient, terminal_gradient


def fla_kernel[F: Callable](fn: F | Callable[[F], F]) -> F:
    """FLA's @dispatch annotates kernels as potentially unapplied decorators."""
    return cast(F, fn)


def _readouts(x: Tensor, updates: int) -> Tensor:
    """Only the last Householder update of a token produces an output."""
    batch, tokens, heads, width = x.shape
    expanded = x.new_zeros(batch, tokens, updates, heads, width)
    expanded[:, :, -1] = x
    return expanded.flatten(1, 2)


def _state_backward(
    q: Tensor,
    k: Tensor,
    w: Tensor,
    g: Tensor,
    do: Tensor,
    dv: Tensor,
    scale: float,
    initial: Tensor | None,
    cu: torch.LongTensor,
    indices: torch.LongTensor,
    group: dist.ProcessGroup,
) -> tuple[Tensor, Tensor]:
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
    from fla.ops.cp.chunk_bwd import chunk_cp_bwd_dh

    def scan(dht: Tensor | None, h0: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        return fla_kernel(chunk_gated_delta_rule_bwd_dhu)(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            g=g,
            scale=scale,
            h0=h0,
            dht=dht,
            cu_seqlens=cu,
            chunk_indices=indices,
        )

    # The last rank already knows its terminal gradient is zero. Its full
    # backward scan provides the additive term without a separate summary.
    rank, size = group.rank(), group.size()
    last = rank == size - 1
    docs, heads, key, value = len(cu) - 1, k.size(2), k.size(3), do.size(3)
    if last:
        assert initial is not None
        dh, grad, dv_new = scan(None, initial)
    if size == 2:
        if not last:
            grad = q.new_empty((docs, heads, key, value), dtype=torch.float32)
        terminal = terminal_gradient(grad, None, group, state_v_first=False)
    else:
        # Each document has its own affine map dH_in = local + dM @ dH_out.
        # FLA visits every chunk in reverse order, including long-range tails.
        summary = q.new_zeros((docs, heads, key, value + key), dtype=torch.float32)
        if last:
            summary[..., :value] = grad
        elif rank:
            for i in range(docs):
                chunk_cp_bwd_dh(
                    q=q,
                    k=k,
                    w=w,
                    do=do,
                    dv=dv,
                    g=g,
                    scale=scale,
                    dhm=summary[i],
                    cu_seqlens=cu[i : i + 2],
                )
        terminal = packed_terminal_gradient(summary, group, value)
    if not last:
        # The gathered summaries already include our contribution to earlier
        # ranks. Only the gradients within this shard remain to be computed.
        dh, _, dv_new = scan(terminal, None)
    return dh, dv_new


def gdp_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A: Tensor,
    scale: float,
    num_householder: int,
    initial_state: Tensor | None,
    do: Tensor,
    cu_seqlens: Tensor,
    chunk_indices_dp: Tensor,
    group: dist.ProcessGroup,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Differentiate the expanded delta rule and keep the original token readouts."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.common.chunk_o import chunk_bwd_dv_local
    from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
    from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
    from fla.ops.utils import chunk_local_cumsum

    cu = cast(torch.LongTensor, cu_seqlens)
    indices = cast(torch.LongTensor, chunk_indices_dp)
    q = _readouts(q, num_householder)
    do = _readouts(do, num_householder)
    # Reuse the local WY factors and value gradients for both the summary
    # and the full backward. Neither depends on a downstream rank.
    w, u = fla_kernel(chunk_gated_delta_rule_fwd_wy)(
        k=k, v=v, beta=beta, A=A, g=g, cu_seqlens=cu, chunk_indices=indices
    )
    dv = fla_kernel(chunk_bwd_dv_local)(
        q=q, k=k, do=do, g=g, scale=scale, cu_seqlens=cu, chunk_indices=indices
    )
    dh, dv = _state_backward(
        q, k, w, g, do, dv, scale, initial_state, cu, indices, group
    )
    # GDP saves one state per 64 tokens. The backward needs one state
    # per 64 updates, replayed from this rank's exact forward boundary.
    h, v_new, _ = fla_kernel(chunk_gated_delta_rule_fwd_h)(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        cu_seqlens=cu,
        chunk_indices=indices,
    )
    del w, u
    dq, dk, dv, db, dg = fla_kernel(chunk_gated_delta_rule_bwd_wy_dqkg)(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        cu_seqlens=cu,
        chunk_indices=indices,
    )
    assert dg is not None
    cumsum = cast(Callable[..., Tensor], chunk_local_cumsum)
    dg = cumsum(g=dg, chunk_size=64, reverse=True, cu_seqlens=cu, chunk_indices=indices)
    # Decay occurs before the first update and queries read the last.
    dq = dq[:, num_householder - 1 :: num_householder].contiguous()
    dg = dg[:, ::num_householder].contiguous()
    return dq, dk, dv, db, dg
