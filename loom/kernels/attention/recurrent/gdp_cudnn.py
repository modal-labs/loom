"""cuDNN GDP on Blackwell with exact FP32 context handoff."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from ...autograd import Function, FunctionCtx
from .scan import handoff, packed_terminal_gradient, terminal_gradient


def supported(q: Tensor, k: Tensor, v: Tensor, updates: int) -> bool:
    from cudnn.linear_attention.frost.kernel.gdp_bprop_v64_config import MAX_EXPAND_NUM

    # The V=64 backward kernel stages two gates per update in shared memory.
    key, value = q.size(-1), v.size(-1)
    return (
        q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and key == k.size(-1)
        and key in (64, 128)
        and (value == 128 or (value == 64 and updates <= MAX_EXPAND_NUM[key]))
    )


def _terminal(
    q: Tensor,
    k: Tensor,
    g: Tensor,
    beta: Tensor,
    do: Tensor,
    cu: Tensor,
    updates: int,
    group: dist.ProcessGroup,
) -> Tensor | None:
    from cudnn.linear_attention.ops import gated_delta_product_summary_bwd

    rank, size = group.rank(), group.size()
    docs, heads, value, key = len(cu) - 1, q.size(1), do.size(-1), q.size(-1)
    # Rank zero receives a gradient but has no predecessor to send one to.
    if rank:
        result = gated_delta_product_summary_bwd(
            q,
            k,
            g,
            beta,
            do,
            cu,
            updates,
            output_transition=size > 2,
            use_qk_l2norm_in_kernel=True,
            batch_invariant=True,
        )
    if size == 2:
        # Only the last rank contributes, with zero incoming gradient.
        grad = (
            result
            if rank
            else q.new_empty(docs, heads, value, key, dtype=torch.float32)
        )
        return terminal_gradient(grad, None, group, state_v_first=True)

    if rank:
        # cuDNN uses dH_in = grad + dH_out @ transition with [V, K] states.
        # The packed merge consumes [grad.T | transition.T] for each head.
        grad, transition = result
        summary = torch.cat((grad.mT, transition.mT), dim=-1)
    else:
        summary = q.new_zeros(docs, heads, key, value + key, dtype=torch.float32)
    terminal = packed_terminal_gradient(summary, group, value)
    return None if terminal is None else terminal.mT.contiguous()


class _GDPContext(
    FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]
):
    group: dist.ProcessGroup | None
    updates: int
    recompute: bool


class CuDNNGDP(Function):
    """Keep only the shard boundary and replay SiLU from its own backward inputs."""

    @staticmethod
    def forward(
        ctx: _GDPContext,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        updates: int,
        cu: Tensor,
        group: dist.ProcessGroup | None,
        pre: tuple[Tensor, Tensor, Tensor] | None,
    ) -> Tensor:
        from cudnn.linear_attention.ops import gated_delta_product

        # The layer packs the batch into one row, with offsets in real tokens.
        assert q.size(0) == 1

        def scan(initial: Tensor | None) -> tuple[Tensor, Tensor]:
            # FROST can split long sequences at checkpoint boundaries. Put
            # the first one beyond all expanded updates so each document
            # follows the same FP32 recurrence with or without CP.
            return gated_delta_product(
                q[0],
                k[0],
                v[0],
                g[0],
                beta[0],
                cu,
                updates,
                initial_state=initial,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                batch_invariant=True,
                checkpoint_every_n_tokens=1 << max(20, k.size(1).bit_length()),
                checkpoint_after_block=True,
            )[:2]

        if group is None:
            initial = None
            out, _ = scan(initial)
        else:
            shape = (len(cu) - 1, v.size(2), v.size(-1), k.size(-1))
            (out, _), initial = handoff(group, shape, q.device, scan)
        ctx.group, ctx.updates, ctx.recompute = group, updates, pre is not None
        if pre is not None:
            q, k, v = pre
        ctx.save_for_backward(q, k, v, g, beta, cu, initial)
        return out.unsqueeze(0)

    @staticmethod
    def backward(ctx: _GDPContext, do: Tensor) -> tuple[Tensor | None, ...]:
        from cudnn.linear_attention.ops.gdp import run_gdp_bwd

        q, k, v, g, beta, cu, initial = ctx.saved_tensors
        if ctx.recompute:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        q, k, v, g, beta, do = (t[0] for t in (q, k, v, g, beta, do.contiguous()))
        terminal = None
        if ctx.group is not None:
            terminal = _terminal(q, k, g, beta, do, cu, ctx.updates, ctx.group)
        grads = run_gdp_bwd(
            do,
            q,
            k,
            v,
            g,
            beta,
            cu,
            ctx.updates,
            q.size(-1) ** -0.5,
            initial_state=initial,
            d_final_state=terminal,
            use_qk_l2norm_in_kernel=True,
            batch_invariant=True,
        )
        return tuple(grad.unsqueeze(0) for grad in grads[:5]) + (None,) * 4
