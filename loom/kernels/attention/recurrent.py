"""Shared chunk-aligned token layout and FP32 state handoff for GDN and KDA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx
from .cp_exchange import ContextExchange, Redistribute, aligned_context_exchange

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext

    from .kda import KDAState


@lru_cache(maxsize=64)
def _offsets(
    widths: tuple[int, ...], stream: torch.cuda.Stream, _inference: bool
) -> tuple[Tensor, Tensor]:
    cpu = torch.tensor(
        tuple(accumulate(widths, initial=0)), dtype=torch.int32, device="cpu"
    )
    return cpu.to(stream.device, non_blocking=True), cpu


def document_offsets(
    widths: tuple[int, ...], device: torch.device
) -> tuple[Tensor, Tensor]:
    # Keep inference tensors out of backward, even when the same pack repeats.
    return _offsets(
        widths, torch.cuda.current_stream(device), torch.is_inference_mode_enabled()
    )


@lru_cache(maxsize=64)
def _valid_rows(
    widths: tuple[int, ...], device: torch.device, _inference: bool
) -> Tensor:
    rows = np.arange(sum(widths)) + np.repeat(np.cumsum(np.array(widths) == 0), widths)
    return torch.from_numpy(rows).to(device, non_blocking=True)


@dataclass(frozen=True)
class RecurrentLayout:
    """Only the scan changes ownership. Convolutions and LoRA keep their rows."""

    widths: tuple[int, ...]
    group: dist.ProcessGroup | None = None
    plan: ContextExchange | None = None

    @classmethod
    def align(
        cls,
        widths: tuple[int, ...],
        group: dist.ProcessGroup | None,
        device: torch.device,
    ) -> RecurrentLayout:
        if group is None or all(w % 64 == 0 for w in widths):
            return cls(widths, group)
        plan, local = aligned_context_exchange(
            widths, group.size(), group.rank(), 64, device
        )
        return cls(local, group, plan)

    @property
    def lengths(self) -> tuple[int, ...]:
        # Empty trailing shards must have state slots. The dummy row has
        # no loss, and all remaining ranks also have empty shards.
        return tuple(max(1, w) for w in self.widths)

    def move(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        if self.plan is None:
            return inputs
        columns = [x.flatten(2) for x in inputs]
        wire = torch.cat(columns, -1) if len(columns) > 1 else columns[0]
        wire = Redistribute.apply(wire, self.plan, self.group, False)
        if 0 in self.widths:
            valid = _valid_rows(
                self.widths, wire.device, torch.is_inference_mode_enabled()
            )
            padded = wire.new_zeros(1, sum(self.lengths), wire.size(-1))
            wire = padded.index_copy_(1, valid, wire)
        parts = wire.split([x.size(-1) for x in columns], -1)
        return tuple(
            part.contiguous().view(1, -1, *x.shape[2:])
            for part, x in zip(parts, inputs, strict=True)
        )

    def restore(self, out: Tensor) -> Tensor:
        if self.plan is None:
            return out
        if 0 in self.widths:
            valid = _valid_rows(
                self.widths, out.device, torch.is_inference_mode_enabled()
            )
            out = out.index_select(1, valid)
        return Redistribute.apply(out, self.plan, self.group, True)


def handoff(
    group: dist.ProcessGroup,
    shape: tuple[int, ...],
    device: torch.device,
    scan: Callable[[Tensor | None], tuple[Tensor, Tensor | None]],
) -> tuple[Tensor, Tensor | None]:
    """Run the local scan once with the exact state produced by its predecessor."""
    state = None
    for peer in range(group.size()):
        if peer == group.rank():
            initial = state
            out, state = scan(initial)
        elif peer + 1 < group.size():
            state = torch.empty(shape, dtype=torch.float32, device=device)
        if peer + 1 < group.size():
            assert state is not None
            dist.broadcast(state.detach(), group=group, group_src=peer)
    return out, initial


class _StateContext(FunctionCtx):
    group: dist.ProcessGroup
    shape: torch.Size


class _Initial(Function):
    """Send FLA's initial state gradient to the preceding CP rank."""

    @staticmethod
    def forward(
        ctx: _StateContext, q: Tensor, initial: Tensor, group: dist.ProcessGroup
    ) -> Tensor:
        ctx.group = group
        return initial

    @staticmethod
    def backward(ctx: _StateContext, grad: Tensor) -> tuple[None, None, None]:
        group = ctx.group
        work = grad.contiguous()
        for peer in range(group.rank(), 0, -1):
            dist.broadcast(work, group=group, group_src=peer)
        return None, None, None


class _Terminal(Function):
    """Receive the next rank's state gradient before FLA's local backward."""

    @staticmethod
    def forward(
        ctx: _StateContext, out: Tensor, final: Tensor, group: dist.ProcessGroup
    ) -> Tensor:
        ctx.group, ctx.shape = group, final.shape
        return out

    @staticmethod
    def backward(ctx: _StateContext, dy: Tensor) -> tuple[Tensor, Tensor, None]:
        group = ctx.group
        terminal = dy.new_empty(ctx.shape, dtype=torch.float32)
        for peer in range(group.size() - 1, group.rank(), -1):
            dist.broadcast(terminal, group=group, group_src=peer)
        return dy, terminal, None


def delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    group: dist.ProcessGroup | None = None,
    widths: tuple[int, ...] | None = None,
    *,
    lower_bound: float | None = None,
    state: KDAState | None = None,
    context: FLACPContext | None = None,
) -> Tensor:
    """Keep the 64-token cuts and token permutation independent of the backend."""
    layout = RecurrentLayout.align(widths or (q.size(1),), group, q.device)
    if beta.dtype == q.dtype:
        q, k, v, g, beta = layout.move(q, k, v, g, beta)
    else:
        # KDA keeps the update gate in FP32.
        q, k, v, g = layout.move(q, k, v, g)
        (beta,) = layout.move(beta)
    lengths = layout.lengths
    if context is None:
        cu, cpu = document_offsets(lengths, q.device)
    else:
        cu, cpu = context.cu_seqlens, context.cu_seqlens_cpu
        assert cu is not None and cpu is not None
    if (
        context is None
        and q.size(-1) == v.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        if lower_bound is None:
            from .gated_delta import direct_delta_rule

            out = direct_delta_rule(q, k, v, g, beta, log_decay, dt_bias, group, cu)
        else:
            from .kda import kimi_delta_rule

            out = kimi_delta_rule(
                q, k, v, g, beta, log_decay, dt_bias, lower_bound, group, lengths, state
            )
        return layout.restore(out)

    # FLA covers other head dimensions and GPUs.
    if lower_bound is None:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as run

        options = {}
    else:
        from fla.ops.kda import chunk_kda as run

        options = dict(safe_gate=True, lower_bound=lower_bound, state_v_first=True)

    def scan(initial: Tensor | None) -> tuple[Tensor, Tensor | None]:
        if initial is not None:
            initial = _Initial.apply(q, initial, group)
        send = group is not None and group.rank() + 1 < group.size()
        out, final = run(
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
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
            cp_context=context,
            initial_state=initial,
            output_final_state=send,
            **options,
        )
        if send:
            out = _Terminal.apply(out, final, group)
        return out, final

    if group is None:
        return scan(None)[0]
    shape = (len(cu) - 1, v.size(2), k.size(-1), v.size(-1))
    out, _ = handoff(group, shape, q.device, scan)
    return layout.restore(out)
