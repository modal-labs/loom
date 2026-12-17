"""Gate/up and activation share one autograd node for the packed MXFP8 input adjoint."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..quack import gemm
from .blockscaled import NativePeerWeight
from .gated_mxfp8_backward import gated_mxfp8_replay_backward
from .grouped_linear import FactorGradient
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
        Tensor,
    ]
):
    load_bank: Callable[[], NativePeerWeight]
    plan: NativePeerPlan
    activation: str
    gradients: tuple[FactorGradient, ...]


class PeerGateActivation(Function):
    @staticmethod
    def forward(
        ctx: _PeerGateActivationCtx,
        x: Tensor,
        low: Tensor,
        weights: tuple[Tensor, Tensor, Tensor],
        source: Tensor,
        dest: Tensor,
        slots: Tensor,
        cu: Tensor,
        lora_cu: Tensor,
        bank: NativePeerWeight,
        plan: NativePeerPlan,
        activation: str,
        events: dict[str, torch.cuda.Event] | None,
        bias: Tensor | None,
        gradients: tuple[FactorGradient, ...],
        *edges: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        gate_b, up_b, down_a = weights
        ctx.gradients = gradients
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = _dispatch_gate_up(
                x, low, source, cu, bank, plan, events, bias
            )
            gate_r, up_r = (t.contiguous() for t in shared.chunk(2, dim=-1))
            gate = gemm(gate_r, gate_b.mT, cu_seqlens_m=lora_cu, tuned=False)
            up = gemm(up_r, up_b.mT, cu_seqlens_m=lora_cu, tuned=False)
        ctx.load_bank, ctx.plan, ctx.activation = bank.for_backward(), plan, activation
        with torch.profiler.record_function("Expert activation"):
            assert plan.save_preactivation is not None
            act, mixed, scales = activate_and_save(
                pre, gate, up, activation, plan.save_preactivation
            )
            projection = gate_r, up_r, gate_b, up_b, cu, lora_cu, dest, slots
            ctx.save_for_backward(mixed, scales, down_a, *projection)
            # The down projection reuses the saved values without gradients.
            ctx.mark_non_differentiable(mixed)
            ctx.set_materialize_grads(False)
            reduced = gemm(act, down_a.mT, cu_seqlens_m=lora_cu, tuned=False)
            return act, reduced, mixed

    @staticmethod
    def backward(
        ctx: _PeerGateActivationCtx,
        grad: Tensor | None,
        grad_lora: Tensor | None,
        _grad_mixed: None,
    ) -> tuple[Tensor | None, ...]:
        pre, pre_scales, down_a, *projection = ctx.saved_tensors
        gate_r, up_r, gate_b, up_b, cu, lora_cu, dest, slots = projection
        # Reserve owner weight draws before activation draws.
        bank = ctx.load_bank()

        def weight_grad(index: int, g: Tensor, x: Tensor) -> Tensor | None:
            if not ctx.needs_input_grad[index - 3]:
                return None
            return ctx.gradients[index].project(g, x, lora_cu)

        with torch.profiler.record_function(
            "Expert activation backward and MXFP8 cast"
        ):
            rounding = ctx.plan.reserve_activation_grad(bank, pre.numel())
            dlow = grad_lora.contiguous() if grad_lora is not None else None
            dr = (
                gemm(dlow, down_a, cu_seqlens_m=lora_cu, tuned=False)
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
            dda = weight_grad(2, dlow, act) if dlow is not None else None
            del dr, act
        with torch.profiler.record_function("Gate/up projection backward"):
            dgr = gemm(dg, gate_b, cu_seqlens_m=lora_cu, tuned=False)
            dur = gemm(du, up_b, cu_seqlens_m=lora_cu, tuned=False)
            dgb, dub = weight_grad(0, dg, gate_r), weight_grad(1, du, up_r)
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
        return (dx, dlow) + (None,) * 12 + (dgb, dub, dda)
