"""Packed Gated DeltaNet scans with optional context-parallel state exchange."""

from __future__ import annotations

from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .recurrent import handoff, terminal_gradient


class _DirectContext(
    FunctionCtx[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, torch.LongTensor, Tensor | None
    ]
):
    group: dist.ProcessGroup
    scale: float


class _DirectScan(Function):
    """Pass the recurrent state itself at whole-chunk document boundaries."""

    @staticmethod
    def forward(
        ctx: _DirectContext,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        b: Tensor,
        cu: torch.LongTensor,
        group: dist.ProcessGroup,
    ) -> Tensor:
        from flash_qla.ops.gated_delta_rule.chunk import (
            CHUNK_SIZE,
            chunk_local_cumsum,
            fused_gdr_fwd,
            kkt_solve,
        )

        # All ranks prepare their chunks in parallel. Only the scan needs
        # the preceding rank's exact FP32 state, one per document.
        g = chunk_local_cumsum(g=g, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
        a = kkt_solve(k=k, b=b, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
        scale = q.size(-1) ** -0.5

        def scan(initial: Tensor | None) -> tuple[Tensor, Tensor | None]:
            y, _, state = fused_gdr_fwd(
                q,
                k,
                v,
                a,
                g,
                b,
                scale=scale,
                initial_state=initial,
                output_final_state=group.rank() + 1 < group.size(),
                output_h=False,
                cu_seqlens=cu,
                raw_cu_seqlens=cu,
            )
            return y, state

        shape = (len(cu) - 1, v.size(2), k.size(-1), v.size(-1))
        (y, _), initial = handoff(group, shape, q.device, scan)
        # Recompute the local chunk states in backward. Saving them all
        # would keep a full K x V matrix per head per 64 tokens per layer.
        ctx.group = group
        ctx.scale = scale
        ctx.save_for_backward(q, k, v, g, b, a, cu, initial)
        return y

    @staticmethod
    def backward(
        ctx: _DirectContext, do: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, None, None]:
        from flash_qla.ops.gated_delta_rule.chunk import (
            CHUNK_SIZE,
            aggregate_card_state,
            build_cp_context,
            chunk_gated_delta_rule_bwd,
            correct_initial_states,
            correct_terminal_states,
            fused_gdr_dh,
            fused_gdr_h,
        )

        q, k, v, g, b, a, cu, initial = ctx.saved_tensors
        group = ctx.group
        do = do.contiguous()
        # Split long documents into parallel local partitions only in backward.
        # Each partition first computes dH_in assuming zero dH_out.
        cp = build_cp_context(cu, enable_inter=False, num_v_heads=v.size(2))
        if cp.is_intra:
            cu = cast(torch.LongTensor, cp.intra_cp_cu_seqlens)
        _, dh = fused_gdr_dh(
            q,
            k,
            a,
            g,
            b,
            do,
            output_dh0=True,
            output_dh=False,
            scale=ctx.scale,
            cu_seqlens=cu,
        )
        grad = dh
        transition = None
        if cp.is_intra or group.size() > 2:
            # Reconstruct the state transition over *all* chunks. FlashQLA's
            # gate-decay heuristic could otherwise skip a long-range gradient.
            chunks = (cu.diff() + CHUNK_SIZE - 1) // CHUNK_SIZE
            _, h, matrix = fused_gdr_h(
                k,
                v,
                a,
                g,
                b,
                output_h=False,
                output_final_state=True,
                cu_seqlens=cu,
                num_warmup_chunks=cast(
                    torch.LongTensor, chunks[:, None].expand(-1, v.size(2)).contiguous()
                ),
            )
            transition = matrix
        if cp.is_intra:
            # Start from the actual forward boundary and fold the local
            # partitions back into a single summary per document.
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
            rows = cp.seq_map_r2c
            assert rows is not None
            initial = correct_initial_states(initial, h, matrix, mask, rows)
            grad, _ = aggregate_card_state(
                dh,
                matrix,
                mask,
                rows,
                reverse=True,
                transpose_m=True,
                compute_m=False,
            )
            if group.size() > 2:
                _, transition = aggregate_card_state(h, matrix, mask, rows)

        terminal = terminal_gradient(grad, transition, group, state_v_first=False)
        if cp.is_intra:
            terminal = correct_terminal_states(terminal, dh, matrix, mask, rows)
        dq, dk, dv, db, dg, _ = chunk_gated_delta_rule_bwd(
            q,
            k,
            v,
            g,
            b,
            a,
            do,
            dht=terminal,
            scale=ctx.scale,
            initial_state=initial,
            cu_seqlens=cu,
            auto_cp=False,
        )
        return dq, dk, dv, dg, db, None, None


def direct_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    group: dist.ProcessGroup | None,
    cu: Tensor,
) -> Tensor:
    """Run FlashQLA in document order, keeping the caller's token layout."""
    from fla.ops.common.gate import fused_beta_sigmoid
    from fla.ops.gated_delta_rule.gate import fused_gdn_gate
    from flash_qla import chunk_gated_delta_rule

    from .gated_norm import GatedDeltaL2Norm

    q, k = GatedDeltaL2Norm.apply(q), GatedDeltaL2Norm.apply(k)
    # Trainable convolutions return strided QKV views. The direct FlashQLA
    # scan requires packed V even when no boundary exchange was needed.
    v = v.contiguous()
    g = fused_gdn_gate(a, log_decay, dt_bias)
    beta = fused_beta_sigmoid(b)
    if group is not None:
        return _DirectScan.apply(q, k, v, g, beta, cu, group)
    out, _ = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=cu,
        # Automatic intra-GPU cuts depend on all documents in the pack.
        auto_cp=False,
    )
    return out
