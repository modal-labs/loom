"""Kimi Delta Attention with direct FP32 state handoff across context ranks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .recurrent import document_offsets, handoff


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
            summary = kimi_delta_attention_summary_bwd(
                q,
                k,
                g,
                beta,
                dy.contiguous(),
                cu,
                output_transition=True,
                **_options(log_decay, dt_bias, ctx.lower_bound),
            )
            send = torch.stack(summary)
        else:
            send = q.new_zeros(
                2, cu.numel() - 1, *q.shape[1:], q.size(-1), dtype=torch.float32
            )
        recv = send.new_empty(group.size(), *send.shape)
        dist.all_gather_into_tensor(recv.flatten(0, 1), send, group=group)
        # A span maps its leaving gradient to its entering gradient by
        # dH_in = dH_out @ transition + grad. Batch all documents and heads.
        terminal = None
        for i in range(group.size() - 1, group.rank(), -1):
            grad, matrix = recv[i].unbind()
            terminal = (
                grad
                if terminal is None
                else torch.baddbmm(
                    grad.flatten(0, 1), terminal.flatten(0, 1), matrix.flatten(0, 1)
                ).view_as(grad)
            )
        return (dy, terminal, *(None for _ in range(9)))


_WINDOW = 8192


@lru_cache(maxsize=32)
def _windows(
    lengths: tuple[int, ...], device: torch.device, _inference: bool
) -> tuple[Tensor, Tensor, list[tuple[tuple[int, ...], Tensor]]]:
    """Group rows in window-major order while preserving document order."""
    starts = np.repeat(np.cumsum((0, *lengths[:-1])), lengths)
    window = (np.arange(sum(lengths)) - starts) // _WINDOW
    order = np.argsort(window, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    plan = []
    for start in range(0, max(lengths), _WINDOW):
        active = np.flatnonzero(np.array(lengths) > start)
        widths = tuple(min(lengths[i] - start, _WINDOW) for i in active)
        plan.append((widths, torch.from_numpy(active).to(device, non_blocking=True)))
    return (
        torch.from_numpy(order).to(device, non_blocking=True),
        torch.from_numpy(inverse).to(device, non_blocking=True),
        plan,
    )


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

    def scan(
        rows: tuple[Tensor, ...], lengths: tuple[int, ...], entering: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        return kimi_delta_attention(
            rows[0],
            rows[1],
            rows[2],
            rows[3],
            rows[4],
            document_offsets(lengths, q.device)[0],
            initial_state=entering,
            output_final_state=True,
            plan_name="kda_frost",
            **_options(log_decay, dt_bias, lower_bound),
        )

    def advance(initial: Tensor | None) -> tuple[Tensor, Tensor]:
        # Frost may split long sequences according to their final length.
        # Advance every live sequence by at most 8192 tokens per call.
        if max(local) <= _WINDOW:
            return scan(inputs, local, initial)
        order, inverse, windows = _windows(
            local, q.device, torch.is_inference_mode_enabled()
        )
        packed = tuple(x.index_select(0, order) for x in inputs)
        outputs = []
        offset, final = 0, initial
        for counts, ids in windows:
            length = sum(counts)
            chunk = tuple(x.narrow(0, offset, length) for x in packed)
            entering = final.index_select(0, ids) if final is not None else None
            y, leaving = scan(chunk, counts, entering)
            final = (
                leaving
                if final is None or len(counts) == len(local)
                else final.index_copy(0, ids, leaving)
            )
            outputs.append(y)
            offset += length
        assert final is not None
        return torch.cat(outputs).index_select(0, inverse), final

    if group is None:
        return advance(None)[0].view_as(q)

    def run(initial: Tensor | None) -> tuple[Tensor, Tensor]:
        y, final = advance(initial)
        y = _TerminalGradient.apply(
            y,
            final,
            group,
            lower_bound,
            inputs[0],
            inputs[1],
            inputs[3],
            inputs[4],
            document_offsets(local, q.device)[0],
            log_decay,
            dt_bias,
        )
        return y, final

    # A replay already has the entering state, including the empty marker
    # on rank zero. It must not repeat the forward collectives.
    if state is not None and state.initial is not None:
        out, _ = run(state.initial if state.initial.numel() else None)
    else:
        shape = (len(local), v.size(2), v.size(-1), k.size(-1))
        out, initial = handoff(group, shape, q.device, run)
        if state is not None:
            state.initial = (
                initial if initial is not None else q.new_empty(0, dtype=torch.float32)
            )
    return out.unsqueeze(0)
