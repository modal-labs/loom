"""Kimi Delta Attention with direct FP32 state handoff across context ranks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .recurrent import document_offsets, handoff, terminal_gradient


def _options(log_decay: Tensor, dt_bias: Tensor, lower_bound: float) -> dict[str, Any]:
    return dict(
        a_log=log_decay,
        dt_bias=dt_bias.view(log_decay.numel(), -1),
        safe_gate=True,
        gate_lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        batch_invariant=True,
    )


@dataclass
class KDAState:
    """The entering states for all documents, shared with layer replay."""

    initial: Tensor | None = None


class _TerminalContext(FunctionCtx):
    group: dist.ProcessGroup
    lower_bound: float


class _TerminalGradient(Function):
    """Connect local KDA autograd to later ranks' losses."""

    @staticmethod
    def forward(
        ctx: _TerminalContext,
        out: Tensor,
        final: Tensor,
        group: dist.ProcessGroup,
        lower_bound: float,
        *inputs: Tensor,
    ) -> Tensor:
        ctx.group, ctx.lower_bound = group, lower_bound
        ctx.save_for_backward(*inputs)
        return out

    @staticmethod
    def backward(ctx: _TerminalContext, dy: Tensor) -> tuple[Tensor | None, ...]:
        from cudnn.linear_attention.ops import kimi_delta_attention_summary_bwd

        q, k, g, beta, cu, log_decay, dt_bias = ctx.saved_tensors
        group = ctx.group
        if group.rank():
            grad, transition = kimi_delta_attention_summary_bwd(
                q,
                k,
                g,
                beta,
                dy.contiguous(),
                cu,
                output_transition=True,
                **_options(log_decay, dt_bias, ctx.lower_bound),
            )
        else:
            grad = q.new_zeros(
                cu.numel() - 1, *q.shape[1:], q.size(-1), dtype=torch.float32
            )
            transition = grad
        terminal = terminal_gradient(grad, transition, group, state_v_first=True)
        return (dy, terminal, *(None for _ in range(9)))


def kimi_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    lower_bound: float,
    group: dist.ProcessGroup | None,
    local: tuple[int, ...],
    state: KDAState | None,
) -> Tensor:
    from cudnn.linear_attention.ops import kimi_delta_attention

    inputs = tuple(x.flatten(0, 1) for x in (q, k, v, g, beta))

    cu, _ = document_offsets(local, q.device)

    def advance(initial: Tensor | None) -> tuple[Tensor, Tensor]:
        # Frost cuts long sequences only at checkpoint boundaries. Put the
        # first checkpoint past this pack so every document uses a single
        # chronological scan and no checkpoint rows are written. Share one
        # compiled cadence across the common context sizes.
        return kimi_delta_attention(
            *inputs,
            cu_seqlens=cu,
            initial_state=initial,
            output_final_state=True,
            plan_name="kda_frost",
            checkpoint_every_n_tokens=1 << max(20, inputs[0].size(0).bit_length()),
            checkpoint_after_block=True,
            **_options(log_decay, dt_bias, lower_bound),
        )[:2]

    if group is None:
        out, final = advance(None)
    elif state is not None and state.initial is not None:
        # Replay from the entering state, including rank zero's empty marker.
        out, final = advance(state.initial if state.initial.numel() else None)
    else:
        shape = (len(local), v.size(2), v.size(-1), k.size(-1))
        (out, final), initial = handoff(group, shape, q.device, advance)
        if state is not None:
            state.initial = (
                initial if initial is not None else q.new_empty(0, dtype=torch.float32)
            )

    if group is not None:
        out = _TerminalGradient.apply(
            out,
            final,
            group,
            lower_bound,
            inputs[0],
            inputs[1],
            inputs[3],
            inputs[4],
            cu,
            log_decay,
            dt_bias,
        )
    return out.view_as(q)
