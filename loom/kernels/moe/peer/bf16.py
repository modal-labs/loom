"""BF16 gate/up and weight gradients for peer-routed experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ...autograd import Function, FunctionCtx
from ..cute_mlp import _values, expert_bias_grad
from ..torch_mlp import split_weight
from .nvlink import gather_rows, regather_rows
from .pipeline import project_waves

if TYPE_CHECKING:
    from ..torch_mlp import DecodableWeight
    from .native import NativePeerPlan


def weight_grads(
    grad: Tensor, rows: Tensor | None, cu: Tensor, bias_grad: bool
) -> tuple[Tensor | None, Tensor | None]:
    dw = db = None
    if rows is not None:
        dw = (
            F.grouped_mm(grad.T, rows, offs=cu[1:])
            if rows.size(0)
            else grad.new_zeros((cu.numel() - 1, grad.size(1), rows.size(1)))
        )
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
        from .projection import project as project_rows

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
            project_rows(
                chunk,
                weight,
                offsets,
                out,
                bias=bias,
                chunk_rows=chunk.size(0) if waves is not None else None,
            )

        if waves is not None and rows.size(0):
            pre = project_waves(rows, weight.size(-1), waves, project)
        else:
            pre = x.new_empty((rows.size(0), weight.size(-1)))
            if rows.size(0):
                project(rows, cu, pre)
        ctx.plan = plan
        saved_weight, ctx.packed = split_weight(bank)
        # Checkpointing trades a second gather for keeping one input per
        # token instead of one per route across the entire forward pass.
        save_rows = ctx.needs_input_grad[6]
        regather = save_rows and plan.regather_inputs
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
        from .native import _return_gate_grad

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
            rows = regather_rows(rows, source, topk=ctx.plan.topk, plan=ctx.plan.route)
        dw, db = weight_grads(grad, rows, cu, ctx.needs_input_grad[-1])
        return dx, dshared, None, None, None, None, dw, None, db
