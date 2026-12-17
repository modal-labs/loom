"""Kimi Delta Attention with contiguous context-parallel state exchange."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx
from .cp_exchange import Redistribute, aligned_context_exchange
from .gated_delta import document_offsets

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _exchange(
    cp: FLACPContext,
    q: Tensor,
    summary: tuple[Tensor, Tensor] | None,
    *,
    backward: bool,
    sequences: int = 1,
) -> tuple[Tensor | None, Tensor | None]:
    # A span transforms its incoming state as S -> S @ transition + update.
    # Gather one pair per rank, then let cuDNN fold only the ranks belonging
    # to this document, in forward or reverse order.
    group = cp.group
    assert group is not None
    rank = group.rank()
    send = (
        torch.stack(summary)
        if summary is not None
        else q.new_zeros(2, sequences, *q.shape[1:], q.size(-1), dtype=torch.float32)
    )
    recv = send.new_empty(group.size(), *send.shape)
    dist.all_gather_into_tensor(recv.flatten(0, 1), send, group=group)
    if backward:
        spans = recv[rank + 1 : rank + 1 + (cp.post_num_ranks or 0)]
    else:
        spans = recv[rank - (cp.pre_num_ranks or 0) : rank]
    if not spans.size(0):
        return None, None
    return spans[:, 0].flatten(0, 1).contiguous(), spans[:, 1].flatten(
        0, 1
    ).contiguous()


def _options(log_decay: Tensor, dt_bias: Tensor, lower_bound: float) -> dict[str, Any]:
    return dict(
        a_log=log_decay,
        dt_bias=dt_bias.view(log_decay.numel(), -1),
        safe_gate=True,
        gate_lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )


@dataclass
class KDAState:
    """The state entering the first local document, shared with layer replay."""

    initial: Tensor | None = None


class _ScanCtx(FunctionCtx):
    cp: FLACPContext
    lower_bound: float


class _ContextScan(Function):
    """cuDNN's stock autograd does not exchange reverse summaries."""

    @staticmethod
    def forward(
        ctx: _ScanCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        cu: Tensor,
        log_decay: Tensor,
        dt_bias: Tensor,
        lower_bound: float,
        cp: FLACPContext,
        state: KDAState | None,
    ) -> Tensor:
        from cudnn.linear_attention.ops import kimi_delta_attention_summary

        options = _options(log_decay, dt_bias, lower_bound)
        if state is not None and state.initial is not None:
            # A single update from zero recreates the exact incoming state
            # without re-running the summary or the CP all-gather. An empty
            # tensor marks a rank that participated but starts a document.
            update = state.initial if state.initial.numel() else None
            transition = torch.zeros_like(update) if update is not None else None
        else:
            # Only the last document can continue onto the next rank.
            summary = None
            if not cp.is_last_rank:
                assert cp.cu_seqlens_cpu is not None
                start = int(cp.cu_seqlens_cpu[-2])
                summary = kimi_delta_attention_summary(
                    k[start:],
                    v[start:],
                    g[start:],
                    beta[start:],
                    cu[-2:] - cu[-2],
                    batch_invariant=True,
                    **options,
                )
            update, transition = _exchange(cp, q, summary, backward=False)
        out, _, _, initial, context = torch.ops.cudnn.kimi_delta_attention_fwd(
            q,
            k,
            v,
            g,
            beta,
            cu,
            q.size(-1) ** -0.5,
            plan_name="kda_frost",
            preceding_state_update=update,
            preceding_transition=transition,
            output_context=True,
            **options,
        )
        if state is not None:
            state.initial = initial
        ctx.cp = cp
        ctx.lower_bound = lower_bound
        ctx.save_for_backward(
            q, k, v, g, beta, cu, log_decay, dt_bias, initial, context
        )
        return out

    @staticmethod
    def backward(ctx: _ScanCtx, dy: Tensor) -> tuple[Tensor | None, ...]:
        from cudnn.linear_attention.ops import kimi_delta_attention_summary_bwd

        q, k, v, g, beta, cu, log_decay, dt_bias, initial, context = ctx.saved_tensors
        cp = ctx.cp
        options = _options(log_decay, dt_bias, ctx.lower_bound)
        dy = dy.contiguous()
        # Only the first document can send gradients to the previous rank.
        summary = None
        if not cp.is_first_rank:
            assert cp.cu_seqlens_cpu is not None
            end = int(cp.cu_seqlens_cpu[1])
            summary = kimi_delta_attention_summary_bwd(
                q[:end],
                k[:end],
                g[:end],
                beta[:end],
                dy[:end],
                cu[:2],
                output_transition=True,
                **options,
            )
        grad, transition = _exchange(cp, q, summary, backward=True)
        dq, dk, dv, dg, dbeta, _, da, dbias = torch.ops.cudnn.kimi_delta_attention_bwd(
            dy,
            q,
            k,
            v,
            g,
            beta,
            cu,
            q.size(-1) ** -0.5,
            plan_name="kda_frost",
            following_state_grad=grad,
            following_transition=transition,
            composed_initial_state=initial if initial.numel() else None,
            context=context if context.numel() else None,
            context_from_forward=bool(context.numel()),
            **options,
        )
        # cuDNN sees [heads, dim]. The checkpoint stores a flat bias.
        return dq, dk, dv, dg, dbeta, None, da, dbias.view_as(dt_bias), None, None, None


class _TerminalContext(FunctionCtx):
    cp: FLACPContext
    lower_bound: float


class _TerminalGradient(Function):
    """Connect local KDA autograd to the later ranks' loss."""

    @staticmethod
    def forward(
        ctx: _TerminalContext,
        out: Tensor,
        final_state: Tensor,
        q: Tensor,
        k: Tensor,
        g: Tensor,
        beta: Tensor,
        cu: Tensor,
        log_decay: Tensor,
        dt_bias: Tensor,
        lower_bound: float,
        cp: FLACPContext,
    ) -> Tensor:
        ctx.cp = cp
        ctx.lower_bound = lower_bound
        ctx.save_for_backward(q, k, g, beta, cu, log_decay, dt_bias)
        return out

    @staticmethod
    def backward(ctx: _TerminalContext, dy: Tensor) -> tuple[Tensor | None, ...]:
        from cudnn.linear_attention.ops import kimi_delta_attention_summary_bwd

        q, k, g, beta, cu, log_decay, dt_bias = ctx.saved_tensors
        summary = None
        if not ctx.cp.is_first_rank:
            summary = kimi_delta_attention_summary_bwd(
                q,
                k,
                g,
                beta,
                dy.contiguous(),
                cu,
                output_transition=True,
                batch_invariant=True,
                **_options(log_decay, dt_bias, ctx.lower_bound),
            )
        sequences = cu.numel() - 1
        grads, transitions = _exchange(
            ctx.cp, q, summary, backward=True, sequences=sequences
        )
        terminal = None
        if grads is not None and transitions is not None:
            # A span maps its leaving gradient to its entering gradient by
            # dH_in = dH_out @ transition + grad. Fold ranks, batching all
            # independent document and head dimensions in the same GEMM.
            blocks = grads.unflatten(0, (-1, sequences))
            matrices = transitions.unflatten(0, (-1, sequences))
            terminal = blocks[-1]
            for i in range(len(blocks) - 2, -1, -1):
                terminal = torch.baddbmm(
                    blocks[i].flatten(0, 1),
                    terminal.flatten(0, 1),
                    matrices[i].flatten(0, 1),
                ).view_as(terminal)
        return (dy, terminal, *(None for _ in range(9)))


def _direct_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    lower_bound: float,
    cp: FLACPContext | None,
    state: KDAState | None,
    widths: tuple[int, ...],
) -> Tensor:
    """Hand off packed FP32 states at document-relative 64-token cuts."""
    from cudnn.linear_attention.ops import kimi_delta_attention

    group = cp.group if cp is not None else None
    size, rank = (group.size(), group.rank()) if group is not None else (1, 0)
    plan = None
    if group is not None and any(w % 64 for w in widths):
        plan, widths = aligned_context_exchange(widths, size, rank, 64, q.device)
        rows = Redistribute.apply(torch.cat((q, k, v, g), -1), plan, group, False)
        beta = Redistribute.apply(beta, plan, group, False)
        if not all(widths):
            # Empty trailing shards need a state slot but contribute no loss.
            def pad(x: Tensor) -> Tensor:
                return torch.cat(
                    [
                        doc
                        if doc.size(1)
                        else torch.nn.functional.pad(
                            doc, (0, 0) * (x.ndim - 2) + (0, 1)
                        )
                        for doc in x.split(widths, 1)
                    ],
                    1,
                )

            rows, beta = pad(rows), pad(beta)
        q, k, v, g = (x.contiguous() for x in rows.chunk(4, dim=-1))

    local = tuple(max(1, w) for w in widths)

    def offsets(lengths: tuple[int, ...]) -> Tensor:
        return document_offsets(
            lengths,
            torch.cuda.current_stream(q.device),
            torch.is_inference_mode_enabled(),
        )

    def scan(
        inputs: tuple[Tensor, ...], lengths: tuple[int, ...], entering: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        y, final = kimi_delta_attention(
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            offsets(lengths),
            initial_state=entering,
            output_final_state=True,
            batch_invariant=True,
            plan_name="kda_frost",
            **_options(log_decay, dt_bias, lower_bound),
        )
        return y, final

    # Checkpoint replay can use the original entering state directly.
    initial = state.initial if state is not None else None
    replay = initial is not None
    for peer in (rank,) if replay else range(size):
        if peer == rank:
            if state is not None and not replay:
                state.initial = (
                    initial
                    if initial is not None
                    else q.new_empty(0, dtype=torch.float32)
                )
            final = initial if initial is not None and initial.numel() else None
            inputs = (q[0], k[0], v[0], g[0], beta[0])
            # Frost may split long sequences according to their final
            # length. Advance every live sequence by at most 8192 tokens.
            if max(local) <= 8192:
                out, final = scan(inputs, local, final)
            else:
                parts = [x.split(local) for x in inputs]
                outputs: list[list[Tensor]] = [[] for _ in local]
                for start in range(0, max(local), 8192):
                    active = [i for i, n in enumerate(local) if n > start]
                    counts = tuple(min(local[i] - start, 8192) for i in active)
                    chunk = tuple(
                        torch.cat([x[i][start : start + 8192] for i in active])
                        for x in parts
                    )
                    ids = torch.tensor(active, device="cpu", dtype=torch.long).to(
                        q.device, non_blocking=True
                    )
                    entering = final.index_select(0, ids) if final is not None else None
                    y, leaving = scan(chunk, counts, entering)
                    final = (
                        leaving
                        if final is None or len(active) == len(local)
                        else final.index_copy(0, ids, leaving)
                    )
                    for i, part in zip(active, y.split(counts), strict=True):
                        outputs[i].append(part)
                out = torch.cat([part for doc in outputs for part in doc])
            if cp is not None:
                out = _TerminalGradient.apply(
                    out,
                    final,
                    q[0],
                    k[0],
                    g[0],
                    beta[0],
                    offsets(local),
                    log_decay,
                    dt_bias,
                    lower_bound,
                    cp,
                )
        elif peer + 1 < size:
            final = q.new_empty(
                (len(local), v.size(2), v.size(-1), k.size(-1)), dtype=torch.float32
            )
        if not replay and peer + 1 < size:
            assert final is not None
            dist.broadcast(final.detach(), group=group, group_src=peer)
            if peer + 1 == rank:
                initial = final
    out = out.unsqueeze(0)
    if plan is not None:
        if widths != local:
            out = torch.cat(
                [
                    part[:, :n]
                    for part, n in zip(out.split(local, 1), widths, strict=True)
                ],
                1,
            )
        return Redistribute.apply(out, plan, group, True)
    return out


def kimi_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    lower_bound: float,
    cu: Tensor | None,
    cpu: Tensor | None,
    context: FLACPContext | None,
    state: KDAState | None = None,
    *,
    batch_invariant: bool = False,
    widths: tuple[int, ...] | None = None,
) -> Tensor:
    if (
        q.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        from cudnn.linear_attention.ops import kimi_delta_attention

        if (
            batch_invariant
            and q.size(0) == 1
            and (widths or cu is None or len(cu) == 2)
        ):
            return _direct_scan(
                q,
                k,
                v,
                g,
                beta,
                log_decay,
                dt_bias,
                lower_bound,
                context,
                state,
                widths or (q.size(1),),
            )
        if cu is None:
            batch, length = q.shape[:2]
            cu = torch.arange(
                0, (batch + 1) * length, length, device=q.device, dtype=torch.int32
            )
        inputs = (
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            g.flatten(0, 1),
            beta.flatten(0, 1),
        )
        if context is not None:
            out = _ContextScan.apply(
                *inputs, cu, log_decay, dt_bias, lower_bound, context, state
            )
        else:
            out, *_ = kimi_delta_attention(
                *inputs,
                cu,
                plan_name="kda_frost",
                **_options(log_decay, dt_bias, lower_bound),
            )
        return out.view_as(q)

    from fla.ops.kda import chunk_kda

    out, _ = chunk_kda(
        q,
        k,
        v,
        g=g,
        beta=beta,
        A_log=log_decay,
        dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=lower_bound,
        state_v_first=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cpu,
        cp_context=context,
    )
    return out
