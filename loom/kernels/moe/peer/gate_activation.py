"""Gate/up and activation share one autograd node for the packed MXFP8 input adjoint."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ...activation.gated_mxfp8_backward import gated_mxfp8_replay_backward
from ...autograd import Function, FunctionCtx
from ...grouped_linear import factor_gradients
from ...quack import gemm
from ..recompute import activate_and_save
from ..weights.blockscaled import NativePeerWeight
from .native import NativePeerPlan, _dispatch_gate_up, _return_gate_grad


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
        lora_cu: Tensor,
        bank: NativePeerWeight,
        plan: NativePeerPlan,
        activation: str,
        bias: Tensor | None,
        down_a: Tensor,
        fp32_lora_delta: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = _dispatch_gate_up(x, low, source, cu, bank, plan, bias)
            gate_r, up_r = (t.contiguous() for t in shared.chunk(2, dim=-1))
            dtype = torch.float32 if fp32_lora_delta else None
            gate, up = (
                gemm(rows, b.mT, out_dtype=dtype, cu_seqlens_m=lora_cu, tuned=False)
                for rows, b in ((gate_r, gate_b), (up_r, up_b))
            )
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
        bank = ctx.load_bank()
        dda = None
        with torch.profiler.record_function(
            "Expert activation backward and MXFP8 cast"
        ):
            rounding = bank.activation_rounding(pre.numel())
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
            if dlow is not None and ctx.needs_input_grad[-2]:
                dda = gemm(dlow.T, act, cu_seqlens_k=lora_cu, tuned=False)
            del dr, act
        with torch.profiler.record_function("Gate/up projection backward"):
            dgr, dgb = factor_gradients(
                dg,
                gate_r,
                gate_b,
                lora_cu,
                input_grad=True,
                weight_grad=ctx.needs_input_grad[2],
            )
            dur, dub = factor_gradients(
                du,
                up_r,
                up_b,
                lora_cu,
                input_grad=True,
                weight_grad=ctx.needs_input_grad[3],
            )
            del dg, du
            assert dgr is not None and dur is not None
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
        return (dx, dlow, dgb, dub) + (None,) * 9 + (dda, None)
