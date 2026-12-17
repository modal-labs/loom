"""Gate/up and activation share one autograd node for the packed MXFP8 input adjoint."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .blockscaled import NativePeerWeight
from .gated_mxfp8_backward import gated_mxfp8_replay_backward
from .grouped_linear import FactorGroups
from .native_peer import NativePeerPlan, _dispatch_gate_up, _return_gate_grad
from .recompute import activate_and_save


class _PeerGateActivationCtx(
    FunctionCtx[
        Tensor,
        Tensor | None,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]
):
    groups: FactorGroups
    load_bank: Callable[[], NativePeerWeight]
    plan: NativePeerPlan
    activation: str


class PeerGateActivation(Function):
    @staticmethod
    def forward(
        ctx: _PeerGateActivationCtx,
        x: Tensor,
        low: Tensor,
        gate_b: Tensor,
        up_b: Tensor,
        source: Tensor,
        dest: Tensor,
        slots: Tensor,
        cu: Tensor,
        groups: FactorGroups,
        bank: NativePeerWeight,
        plan: NativePeerPlan,
        activation: str,
        events: dict[str, torch.cuda.Event] | None,
        bias: Tensor | None,
        down_a: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = _dispatch_gate_up(
                x, low, source, cu, bank, plan, events, bias
            )
            gate_r, up_r = (t.contiguous() for t in shared.chunk(2, dim=-1))
            gate = groups.project(gate_r, gate_b, expand=True)
            up = groups.project(up_r, up_b, expand=True)
        ctx.groups = groups
        ctx.load_bank, ctx.plan, ctx.activation = bank.for_backward(), plan, activation
        with torch.profiler.record_function("Expert activation"):
            assert plan.save_preactivation is not None
            act, mixed, scales = activate_and_save(
                pre, gate, up, activation, plan.save_preactivation
            )
            projection = gate_r, up_r, gate_b, up_b, cu, dest, slots
            ctx.save_for_backward(mixed, scales, down_a, *projection)
            # The down projection reuses the saved values without gradients.
            ctx.mark_non_differentiable(mixed)
            ctx.set_materialize_grads(False)
            reduced = groups.project(act, down_a, expand=False)
            return act, reduced, mixed

    @staticmethod
    def backward(
        ctx: _PeerGateActivationCtx,
        grad: Tensor | None,
        grad_lora: Tensor | None,
        _grad_mixed: None,
    ) -> tuple[Tensor | None, ...]:
        pre, pre_scales, down_a, *projection = ctx.saved_tensors
        gate_r, up_r, gate_b, up_b, cu, dest, slots = projection
        # Reserve owner weight draws before activation draws.
        groups = ctx.groups
        bank = ctx.load_bank()
        dda = None
        with torch.profiler.record_function(
            "Expert activation backward and MXFP8 cast"
        ):
            rounding = ctx.plan.reserve_activation_grad(pre.numel())
            dlow = grad_lora.contiguous() if grad_lora is not None else None
            dr = (
                groups.project(dlow, down_a.mT, expand=True)
                if dlow is not None
                else None
            )
            if grad is None:
                grad, dr = dr, None
            assert grad is not None
            codes, scales, dg, du, act = gated_mxfp8_replay_backward(
                pre,
                pre_scales,
                grad,
                cu,
                ctx.activation,
                grad_lora=dr,
                rounding=rounding,
                reuse_grad_lora=dr is not None,
            )
            if dlow is not None and ctx.needs_input_grad[-1]:
                dda = groups.weight_grad(dlow, act, expand=False)
            del dr, act
        with torch.profiler.record_function("Gate/up projection backward"):
            dgr = groups.project(dg, gate_b.mT, expand=False)
            dgb = (
                groups.weight_grad(dg, gate_r, expand=True)
                if ctx.needs_input_grad[2]
                else None
            )
            dur = groups.project(du, up_b.mT, expand=False)
            dub = (
                groups.weight_grad(du, up_r, expand=True)
                if ctx.needs_input_grad[3]
                else None
            )
            del dg, du
            dx, dlow = _return_gate_grad(
                codes,
                scales,
                torch.cat((dgr, dur), dim=-1),
                cu,
                dest,
                slots,
                bank,
                ctx.plan,
            )
        return (dx, dlow, dgb, dub) + (None,) * 10 + (dda,)
