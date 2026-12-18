"""BF16 gate/up and weight gradients for peer-routed experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..autograd import Function, FunctionCtx
from .cute_mlp import _values, expert_bias_grad
from .nvlink import gather_rows
from .peer_pipeline import project_waves

if TYPE_CHECKING:
    from .native_peer import NativePeerPlan
    from .torch_mlp import DecodableWeight


def weight_grads(
    grad: Tensor, rows: Tensor | None, cu: Tensor, bias_grad: bool, bank: Tensor | None
) -> tuple[Tensor | None, Tensor | None]:
    dw = db = None
    if rows is not None:
        if not rows.size(0):
            dw = grad.new_zeros((cu.numel() - 1, grad.size(1), rows.size(1)))
        elif bank is not None and bank.mT.is_contiguous():
            # Match a transposed bank's storage so dW accumulates contiguously.
            dw = F.grouped_mm(rows.T, grad, offs=cu[1:]).mT
        else:
            dw = F.grouped_mm(grad.T, rows, offs=cu[1:])
    if bias_grad:
        db = expert_bias_grad(grad, cu)
    return dw, db


class _GateCtx(
    FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]
):
    packed: DecodableWeight | None
    plan: NativePeerPlan


class BF16GateUp(Function):
    """Keep source tokens instead of expanded routes when checkpointing dW."""

    @staticmethod
    def forward(
        ctx: _GateCtx,
        x: Tensor,
        low: Tensor,
        source: Tensor,
        dest: Tensor,
        slots: Tensor,
        cu: Tensor,
        bank: Tensor | DecodableWeight,
        plan: NativePeerPlan,
        bias: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        from .peer_gate import gate_mm

        route = plan.route
        if low.size(1):
            main = torch.cuda.current_stream(x.device)
            main.wait_stream(plan.projection_stream)
            low.record_stream(main)
        route.stage(x, extra=low)
        route.gather_stream = plan.projection_stream
        route.gate_chunk_rows = plan.gate_chunk_rows
        rows, local_low, _, waves = gather_rows(
            x, low, source, plan.topk, route, cu if plan.gate_chunk_rows else None
        )
        weight = _values(bank).mT

        def project(chunk: Tensor, offsets: Tensor, out: Tensor) -> None:
            gate_mm(chunk, weight, offsets, out, bias=bias, pipelined=waves is not None)

        if waves is not None and rows.size(0):
            pre = project_waves(rows, weight.size(-1), waves, project)
        else:
            pre = x.new_empty((rows.size(0), weight.size(-1)))
            if rows.size(0):
                project(rows, cu, pre)
        ctx.plan = plan
        ctx.packed = None if isinstance(bank, Tensor) else bank
        saved_weight = bank if isinstance(bank, Tensor) else None
        # Checkpointing trades a second gather for keeping one input per
        # token instead of one per route across the entire forward pass.
        save_rows = ctx.needs_input_grad[6]
        regather = (
            save_rows
            and plan.checkpoint_routes
            and plan.save_preactivation is not None
            and plan.topk > 1
        )
        ctx.save_for_backward(
            cu,
            dest,
            slots,
            plan.reload.gate_up if plan.reload is not None else saved_weight,
            (x if regather else rows) if save_rows else None,
            source if regather else None,
        )
        return pre, local_low

    @staticmethod
    def backward(
        ctx: _GateCtx, dpre: Tensor, dlow: Tensor
    ) -> tuple[Tensor | None, ...]:
        from .native_peer import _return_gate_grad

        cu, dest, slots, weight, rows, source = ctx.saved_tensors
        if ctx.plan.reload is not None:
            assert weight is not None
            bank = ctx.plan.reload.load(weight)
        else:
            bank = weight if weight is not None else ctx.packed
        assert bank is not None
        grad = dpre.contiguous()
        dx, dshared = _return_gate_grad(
            grad, None, dlow, cu, dest, slots, _values(bank), ctx.plan
        )
        if source is not None:
            assert rows is not None
            route = ctx.plan.route
            route.stage(rows)
            rows, _, _, _ = gather_rows(rows, None, source, ctx.plan.topk, route, None)
        dw, db = weight_grads(grad, rows, cu, ctx.needs_input_grad[-1], weight)
        return dx, dshared, None, None, None, None, dw, None, db
