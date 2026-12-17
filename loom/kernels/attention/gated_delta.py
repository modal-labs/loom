"""Packed Gated DeltaNet scans with optional context-parallel state exchange."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx
from .cp_exchange import Redistribute, aligned_context_exchange

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from flash_qla.ops.gated_delta_rule.chunk import FlashQLACPContext


class _FrozenProjection(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor], x: Tensor, weight: Tensor, delta: Tensor
    ) -> Tensor:
        from ..quack import bf16_residual

        ctx.save_for_backward(weight)
        result = bf16_residual(
            x.flatten(0, 1), weight.T, delta.flatten(0, 1), tuned=False
        )
        return result["D"].view_as(delta)

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor], grad: Tensor
    ) -> tuple[Tensor | None, None, Tensor]:
        (weight,) = ctx.saved_tensors
        return grad @ weight if ctx.needs_input_grad[0] else None, None, grad


def project_with_delta(x: Tensor, weight: Tensor, delta: Tensor) -> Tensor:
    """Add a BF16 adapter update in the frozen GEMM's epilogue."""
    if (
        x.ndim == 3
        and x.numel()
        and not weight.requires_grad
        and x.dtype == weight.dtype == delta.dtype == torch.bfloat16
        and all(d % 8 == 0 for d in weight.shape)
        and all(
            t.is_contiguous() and t.storage_offset() % 8 == 0
            for t in (x, weight, delta)
        )
        and training_gpu_family(x.device) == "blackwell"
    ):
        return _FrozenProjection.apply(x, weight, delta)
    return torch.nn.functional.linear(x, weight) + delta


def _flash_context(context: FLACPContext, value_heads: int) -> FlashQLACPContext:
    from flash_qla.ops.gated_delta_rule.chunk import build_cp_context

    # FlashQLA can split long local documents across SMs. Its global builder
    # assumes equal CP shards, so keep Loom's exact inter-rank boundaries.
    assert context.cu_seqlens is not None
    local = build_cp_context(
        context.cu_seqlens,
        cu_seqlens_cpu=context.cu_seqlens_cpu,
        enable_inter=False,
        num_v_heads=value_heads,
    )
    return replace(
        local,
        is_inter=True,
        group=context.group,
        cu_seqlens=context.cu_seqlens,
        cu_seqlens_cpu=context.cu_seqlens_cpu,
        is_first_rank=context.is_first_rank,
        is_last_rank=context.is_last_rank,
        pre_num_ranks=context.pre_num_ranks,
        post_num_ranks=context.post_num_ranks,
    )


def gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    cu: Tensor | None,
    cpu: Tensor | None,
    context: FLACPContext | None,
    *,
    batch_invariant: bool = False,
) -> Tensor:
    if (
        q.size(-1) == v.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        from fla.ops.common.gate import fused_beta_sigmoid
        from fla.ops.gated_delta_rule.gate import fused_gdn_gate
        from flash_qla import chunk_gated_delta_rule as flash_scan

        if batch_invariant:
            from .gated_norm import GatedDeltaL2Norm

            q, k = GatedDeltaL2Norm.apply(q), GatedDeltaL2Norm.apply(k)

        # FlashQLA expects the FP32 log decay and update probability.
        out, _ = flash_scan(
            q,
            k,
            v,
            g=fused_gdn_gate(a, log_decay, dt_bias),
            beta=fused_beta_sigmoid(b),
            use_qk_l2norm_in_kernel=not batch_invariant,
            cu_seqlens=cu,
            # Automatic intra-GPU cuts depend on all documents in the pack.
            # With inter-GPU CP the caller already supplies a per-document plan.
            auto_cp=not batch_invariant,
            cp_context=_flash_context(context, v.size(-2))
            if context is not None
            else None,
        )
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        out, _ = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            A_log=log_decay,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
            cp_context=context,
        )
    return out


@lru_cache(maxsize=64)
def document_offsets(
    widths: tuple[int, ...], stream: torch.cuda.Stream, _inference: bool
) -> Tensor:
    cpu = torch.tensor(
        tuple(accumulate(widths, initial=0)), dtype=torch.int32, device="cpu"
    )
    return cpu.to(stream.device, non_blocking=True)


def backward_windows(width: int) -> int:
    """Bound temporary FP32 state storage independently of sequence length."""
    return max(1, min(32, width // 1024))


@lru_cache(maxsize=32)
def _window_plan(
    tokens: int, windows: int, heads: int, size: int, stream: torch.cuda.Stream
) -> tuple[torch.LongTensor, torch.LongTensor, Tensor, Tensor]:
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE

    # Every CP rank uses the same number of windows. Distribute any surplus
    # chunks over the windows and let only the last one have a partial chunk.
    chunks = (tokens + CHUNK_SIZE - 1) // CHUNK_SIZE
    splits = [i * chunks // windows for i in range(windows + 1)]
    widths = tuple(
        (j - i) * CHUNK_SIZE for i, j in zip(splits[:-1], splits[1:], strict=True)
    )
    widths = (*widths[:-1], tokens - sum(widths[:-1]))
    cu = document_offsets(widths, stream, False)
    counts = torch.tensor(splits, dtype=torch.int32, device="cpu").diff()
    warmup = (
        counts[:, None]
        .expand(-1, heads)
        .contiguous()
        .to(stream.device, non_blocking=True)
    )
    mask = torch.ones((size * windows, heads), dtype=torch.bool, device=stream.device)
    mapping = document_offsets((size * windows,), stream, False)
    return cast(torch.LongTensor, cu), cast(torch.LongTensor, warmup), mask, mapping


class _DirectContext(
    FunctionCtx[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, torch.LongTensor, Tensor | None
    ]
):
    group: dist.ProcessGroup
    scale: float
    windows: int


def _window_gradients(
    ctx: _DirectContext, do: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Parallelize the adjoint of a long document without changing its forward scan."""
    from flash_qla.ops.gated_delta_rule.chunk import (
        CHUNK_SIZE,
        chunk_local_cumsum,
        correct_terminal_states,
        fused_gdr_bwd,
        fused_gdr_dh,
        fused_gdr_h,
        group_reduce_vector,
    )

    q, k, v, g, b, a, cu, initial = ctx.saved_tensors
    group, windows = ctx.group, ctx.windows
    cuts, warmup, mask, mapping = _window_plan(
        q.size(1), windows, v.size(2), group.size(), torch.cuda.current_stream(q.device)
    )
    # Each window acts on the gradient arriving from its right as a linear
    # transition plus the contribution of its own outputs.
    _, _, m = fused_gdr_h(
        k,
        v,
        a,
        g,
        b,
        output_final_state=True,
        output_h=False,
        cu_seqlens=cuts,
        num_warmup_chunks=warmup,
    )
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
        cu_seqlens=cuts,
        num_warmup_chunks=warmup,
    )
    shape = (group.size() * windows, *dh.shape[1:])
    all_dh, all_m = dh.new_empty(shape), m.new_empty(shape)
    dist.all_gather_single(all_dh, dh, group=group)
    dist.all_gather_single(all_m, m, group=group)
    ends = correct_terminal_states(None, all_dh, all_m, mask, mapping)
    terminal = ends.narrow(0, group.rank() * windows, windows)
    # Replay the original recurrence from its real incoming FP32 state.
    h, _, _ = fused_gdr_h(
        k,
        v,
        a,
        g,
        b,
        initial_state=initial,
        output_final_state=False,
        output_h=True,
        cu_seqlens=cu,
    )
    dq, dk, dv, dg, db, _ = fused_gdr_bwd(
        q, k, v, a, g, b, do, terminal, h, scale=ctx.scale, cu_seqlens=cuts
    )
    if k.size(-2) != v.size(-2):
        dq = group_reduce_vector(dq, k.size(-2))
        dk = group_reduce_vector(dk, k.size(-2))
    dg = chunk_local_cumsum(
        dg, chunk_size=CHUNK_SIZE, reverse=True, cu_seqlens=cu, zero_last_chunk=True
    )
    return dq, dk, dv, dg, db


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
        windows: int,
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
        rank, size = group.rank(), group.size()
        shape = (len(cu) - 1, v.size(2), k.size(-1), v.size(-1))
        state = None
        for peer in range(size):
            if peer == rank:
                initial = state
                y, _, state = fused_gdr_fwd(
                    q,
                    k,
                    v,
                    a,
                    g,
                    b,
                    scale=scale,
                    initial_state=initial,
                    output_final_state=peer + 1 < size,
                    output_h=False,
                    cu_seqlens=cu,
                    raw_cu_seqlens=cu,
                )
            elif peer + 1 < size:
                state = q.new_empty(shape, dtype=torch.float32)
            if peer + 1 < size:
                assert state is not None
                dist.broadcast(state, group=group, group_src=peer)

        # Recompute the local chunk states in backward. Saving them all
        # would keep a full K x V matrix per head per 64 tokens per layer.
        ctx.group = group
        ctx.scale = scale
        ctx.windows = windows
        ctx.save_for_backward(q, k, v, g, b, a, cu, initial)
        return y

    @staticmethod
    def backward(
        ctx: _DirectContext, do: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, None, None, None]:
        from flash_qla.ops.gated_delta_rule.chunk import (
            chunk_gated_delta_rule_bwd,
            fused_gdr_dh,
        )

        q, k, v, g, b, a, cu, initial = ctx.saved_tensors
        group = ctx.group
        do = do.contiguous()
        if ctx.windows > 1:
            return (*_window_gradients(ctx, do), None, None, None)
        rank = group.rank()
        # Only the terminal state gradients depend on later ranks. Once
        # they are known the full local backwards can run concurrently.
        terminal = None
        for peer in range(group.size() - 1, 0, -1):
            if rank == peer:
                _, dh = fused_gdr_dh(
                    q,
                    k,
                    a,
                    g,
                    b,
                    do,
                    dht=terminal,
                    output_dh0=True,
                    output_dh=False,
                    scale=ctx.scale,
                    cu_seqlens=cu,
                )
            else:
                dh = q.new_empty(
                    (len(cu) - 1, v.size(2), k.size(-1), v.size(-1)),
                    dtype=torch.float32,
                )
            dist.broadcast(dh, group=group, group_src=peer)
            if rank == peer - 1:
                terminal = dh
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
        return dq, dk, dv, dg, db, None, None, None


def direct_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    group: dist.ProcessGroup,
    widths: tuple[int, ...] | None = None,
) -> Tensor:
    """Run FlashQLA in document order, keeping the caller's token layout."""
    from fla.ops.common.gate import fused_beta_sigmoid
    from fla.ops.gated_delta_rule.gate import fused_gdn_gate
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE

    from .gated_norm import GatedDeltaL2Norm

    widths = widths or (q.size(1),)
    windows = backward_windows(max(widths))
    if windows > 1 and len(widths) > 1:
        # Keep the transition fold independent of other documents. FlashQLA
        # chooses the correction precision based on the number of sequences.
        docs = zip(*(x.split(widths, 1) for x in (q, k, v, a, b)), strict=True)
        return torch.cat(
            [
                direct_delta_rule(qi, ki, vi, ai, bi, log_decay, dt_bias, group)
                for qi, ki, vi, ai, bi in docs
            ],
            1,
        )
    plan = None
    if any(w % CHUNK_SIZE for w in widths):
        plan, widths = aligned_context_exchange(
            widths, group.size(), group.rank(), CHUNK_SIZE, q.device
        )
        # Use one exchange for all the inputs. Only the GDN scan changes
        # ownership. The convolution and LoRA projections keep their rows.
        inputs = (q.flatten(2), k.flatten(2), v.flatten(2), a, b)
        wire = Redistribute.apply(torch.cat(inputs, -1), plan, group, False)
        if 0 in widths:
            # FlashQLA requires nonempty sequences. A dummy row on a rank
            # past the end of the document has no output or incoming loss.
            wire = torch.cat(
                [
                    doc if n else torch.nn.functional.pad(doc, (0, 0, 0, 1))
                    for doc, n in zip(wire.split(widths, 1), widths, strict=True)
                ],
                1,
            )
        parts = wire.split([x.size(-1) for x in inputs], -1)
        q, k, v, a, b = (
            part.contiguous().view(1, -1, *x.shape[2:])
            for part, x in zip(parts, (q, k, v, a, b), strict=True)
        )

    local = tuple(max(1, n) for n in widths)
    cu = document_offsets(
        local, torch.cuda.current_stream(q.device), torch.is_inference_mode_enabled()
    )
    out = _DirectScan.apply(
        GatedDeltaL2Norm.apply(q),
        GatedDeltaL2Norm.apply(k),
        v,
        fused_gdn_gate(a, log_decay, dt_bias),
        fused_beta_sigmoid(b),
        cu,
        group,
        windows,
    )
    if plan is None:
        return out
    if local != widths:
        out = torch.cat(
            [doc[:, :n] for doc, n in zip(out.split(local, 1), widths, strict=True)], 1
        )
    return Redistribute.apply(out, plan, group, True)
