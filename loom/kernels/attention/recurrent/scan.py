"""Shared chunk-aligned token layout and FP32 state handoff for delta rules."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from loom.hardware import training_gpu_family

from ...autograd import Function, FunctionCtx
from ..cp.exchange import AlignBoundaries, aligned_context_exchange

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


def handoff[T, State: Tensor | None](
    group: dist.ProcessGroup,
    shape: tuple[int, ...],
    device: torch.device,
    scan: Callable[[Tensor | None], tuple[T, State]],
) -> tuple[tuple[T, State], Tensor | None]:
    """Run the local scan once with the exact state produced by its predecessor."""
    state = None
    for peer in range(group.size()):
        if peer == group.rank():
            initial = state
            result = scan(initial)
            state = result[1]
        elif peer + 1 < group.size():
            state = torch.empty(shape, dtype=torch.float32, device=device)
        if peer + 1 < group.size():
            assert state is not None
            dist.broadcast(state.detach(), group=group, group_src=peer)
    return result, initial


def terminal_gradient(
    grad: Tensor,
    transition: Tensor | None,
    group: dist.ProcessGroup,
    *,
    state_v_first: bool,
) -> Tensor | None:
    """Compose the parallel state-gradient summaries in reverse rank order."""
    if group.size() == 2:
        # The last rank contributes only the additive term.
        dist.broadcast(grad, group=group, group_src=1)
        return grad if group.rank() == 0 else None

    assert transition is not None
    send = torch.stack((grad, transition))
    recv = send.new_empty(group.size(), *send.shape)
    dist.all_gather_into_tensor(recv.flatten(0, 1), send, group=group)
    terminal = None
    for peer in range(group.size() - 1, group.rank(), -1):
        local, matrix = recv[peer].unbind()
        if terminal is None:
            terminal = local
            continue
        # KDA stores [V, K] and right-multiplies. GDN stores [K, V].
        left, right = (terminal, matrix) if state_v_first else (matrix.mT, terminal)
        terminal = torch.baddbmm(
            local.flatten(0, 1), left.flatten(0, 1), right.flatten(0, 1)
        ).view_as(local)
    return terminal


def packed_terminal_gradient(
    summary: Tensor, group: dist.ProcessGroup, value_size: int
) -> Tensor | None:
    """Compose FLA's [local gradient | transition] for rectangular states."""
    from fla.ops.cp.chunk_merge import chunk_cp_merge

    gathered = summary.new_empty(group.size(), *summary.shape)
    dist.all_gather_into_tensor(gathered.flatten(0, 1), summary, group=group)
    rank = group.rank()
    if rank + 1 == group.size():
        return None
    terminal = summary.new_empty(*summary.shape[:-1], value_size)
    # Each (document, head) has its own independent reverse-order recurrence.
    chunk_cp_merge(
        terminal, gathered.flatten(1, 2), group.size() - 1 - rank, rank, forward=False
    )
    return terminal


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
    num_householder: int | None = None,
    recompute_gdp: bool = False,
    kv_update_major: bool = False,
) -> Tensor:
    """Align 64-token chunks. GDP takes preactivations, GDN and KDA take activated rows."""
    lengths = widths or (q.size(1),)
    # Only the scan moves its boundaries. Convolutions and LoRA keep their rows.
    align = group is not None and any(w % 64 for w in lengths)
    if align:
        assert group is not None
        src, dst, lengths = aligned_context_exchange(
            lengths, group.size(), group.rank(), 64, q.device
        )
        if beta.dtype == q.dtype:
            q, k, v, g, beta = AlignBoundaries.apply(src, dst, group, q, k, v, g, beta)
        else:
            # KDA keeps the update gate in FP32.
            q, k, v, g = AlignBoundaries.apply(src, dst, group, q, k, v, g)
            (beta,) = AlignBoundaries.apply(src, dst, group, beta)

    def restore(out: Tensor) -> Tensor:
        if align:
            (out,) = AlignBoundaries.apply(dst, src, group, out)
        return out

    if context is None:
        cu, cpu = document_offsets(lengths, q.device)
    else:
        cu, cpu = context.cu_seqlens, context.cu_seqlens_cpu
        assert cu is not None and cpu is not None
    if (
        context is None
        and num_householder is None
        and q.size(-1) == v.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        if lower_bound is None:
            from .gdn import direct_delta_rule

            out = direct_delta_rule(q, k, v, g, beta, log_decay, dt_bias, group, cu)
        else:
            from .kda import kimi_delta_rule

            out = kimi_delta_rule(
                q, k, v, g, beta, log_decay, dt_bias, lower_bound, group, cu, state
            )
        return restore(out)

    options: dict[str, Tensor | float | int]
    if num_householder is not None:
        # Move whole tokens across ranks before unpacking the consecutive
        # updates. The checkpoint stores [heads, updates] within each row.
        def updates(x: Tensor) -> Tensor:
            rows = x.unflatten(2, (-1, num_householder)).transpose(2, 3)
            # For one token, flatten alone leaves the heads strided.
            return rows.flatten(1, 2).contiguous()

        if kv_update_major:
            # The frozen convolution has already transposed the inner axes.
            k, v = (
                x.view(1, x.size(1) * num_householder, -1, x.size(-1)) for x in (k, v)
            )
        else:
            k, v = updates(k), updates(v)
        beta = updates(beta).float().sigmoid()
        g = -log_decay.float().exp() * F.softplus(g.float() + dt_bias.float())
        if lower_bound is not None:
            g = g.clamp_min(lower_bound)
        # GDP applies SiLU after alignment so the scan and SiLU backward
        # share the same preactivations, including rows from other ranks.
        pre = (q, k, v) if recompute_gdp and torch.is_grad_enabled() else None
        q, k, v = F.silu(q), F.silu(k), F.silu(v)
        peers = (
            group
            if group is not None and group.size() > 1 and context is None
            else None
        )
        # Explicit, uneven CP shards use FLA's own context and state exchange.
        if context is None and training_gpu_family(q.device) == "blackwell":
            from .gdp_cudnn import CuDNNGDP, supported

            if supported(q, k, v, num_householder):
                return restore(
                    CuDNNGDP.apply(q, k, v, g, beta, num_householder, cu, peers, pre)
                )
        if pre is not None or peers is not None:
            from .gdp import GDP

            return restore(
                GDP.apply(
                    q, k, v, g, beta, num_householder, cu, cpu, peers, context, pre
                )
            )
        from fla.ops.gated_delta_product import chunk_gated_delta_product as run

        options = dict(num_householder=num_householder)
    else:
        options = dict(
            A_log=log_decay,
            dt_bias=dt_bias,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        if lower_bound is None:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as run
        else:
            from fla.ops.kda import chunk_kda as run

            options.update(safe_gate=True, lower_bound=lower_bound, state_v_first=True)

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
            use_qk_l2norm_in_kernel=True,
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
    (out, _), _ = handoff(group, shape, q.device, scan)
    return restore(out)
