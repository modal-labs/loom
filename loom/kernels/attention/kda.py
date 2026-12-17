"""Kimi Delta Attention with contiguous context-parallel state exchange."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _exchange(
    cp: FLACPContext,
    q: Tensor,
    summary: tuple[Tensor, Tensor] | None,
    *,
    backward: bool,
) -> tuple[Tensor | None, Tensor | None]:
    # A span transforms its incoming state as S -> S @ transition + update.
    # Gather one pair per rank, then let cuDNN fold only the ranks belonging
    # to this document, in forward or reverse order.
    group = cp.group
    assert group is not None
    rank = group.rank()
    send = (
        torch.cat(summary)
        if summary is not None
        else q.new_zeros(2, *q.shape[1:], q.size(-1), dtype=torch.float32)
    )
    recv = send.new_empty(group.size(), *send.shape)
    dist.all_gather_into_tensor(recv.flatten(0, 1), send, group=group)
    if backward:
        spans = recv[rank + 1 : rank + 1 + (cp.post_num_ranks or 0)]
    else:
        spans = recv[rank - (cp.pre_num_ranks or 0) : rank]
    if not spans.size(0):
        return None, None
    return spans[:, 0].contiguous(), spans[:, 1].contiguous()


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
) -> Tensor:
    if (
        q.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        from cudnn.linear_attention.ops import kimi_delta_attention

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
