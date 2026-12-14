"""Gate/up and activation share one autograd node for the packed MXFP8 input adjoint."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..quack import gemm
from .blockscaled import NativePeerWeight
from .cute_mlp import _factor_gradients
from .gated_mxfp8_backward import gated_mxfp8_backward, gated_mxfp8_replay_backward
from .inkling_dequant_cuda import cast_nvfp4_rows
from .native_peer import NativePeerPlan, _dispatch_gate_up, _return_gate_grad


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
        expert_scales: Tensor | None,
        plan: NativePeerPlan,
        activation: str,
        events: dict[str, torch.cuda.Event] | None,
        bias: Tensor | None,
        down_a: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = _dispatch_gate_up(
                x, low, source, cu, bank, plan, events, bias
            )
            gate_r, up_r = (t.contiguous() for t in shared.chunk(2, dim=-1))
            gate = gemm(gate_r, gate_b.mT, cu_seqlens_m=lora_cu, tuned=False)
            up = gemm(up_r, up_b.mT, cu_seqlens_m=lora_cu, tuned=False)
        ctx.load_bank, ctx.plan, ctx.activation = bank.for_backward(), plan, activation
        common = gate_r, up_r, gate_b, up_b, cu, lora_cu, dest, slots
        with torch.profiler.record_function("Expert activation"):
            if down_a is not None:
                from .recompute import activate_and_save

                assert plan.save_preactivation is not None
                act, mixed, scales = activate_and_save(
                    pre, gate, up, activation, plan.save_preactivation
                )
                ctx.save_for_backward(mixed, scales, down_a, *common)
                # Down replay shares this storage. Never allocate gradients for
                # the saved values.
                ctx.mark_non_differentiable(mixed)
                ctx.set_materialize_grads(False)
                reduced = gemm(act, down_a.mT, cu_seqlens_m=lora_cu, tuned=False)
                return act, reduced, mixed
            act = torch.empty_like(gate)
            packed = cast_nvfp4_rows(
                act, cu, expert_scales, gated=(pre, gate, up, activation)
            )
        ctx.save_for_backward(pre, gate, up, *common)
        ctx.mark_non_differentiable(*packed)
        ctx.set_materialize_grads(False)
        # Two gradient edges share one read-only BF16 allocation. The backward
        # kernel can add base and LoRA dAct in registers before differentiating.
        return act, act.view_as(act), *packed

    @staticmethod
    def backward(
        ctx: _PeerGateActivationCtx,
        grad: Tensor | None,
        grad_lora: Tensor | None,
        *packed_grads: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        pre, second, third, gate_r, up_r, gate_b, up_b, cu, lora_cu, dest, slots = (
            ctx.saved_tensors
        )
        # Reserve owner weight draws before activation draws in both gate paths.
        bank = ctx.load_bank()
        dda = None
        with torch.profiler.record_function(
            "Expert activation backward and MXFP8 cast"
        ):
            rounding = ctx.plan.reserve_activation_grad(pre.numel())
            if ctx.plan.save_preactivation is not None:
                pre_scales, down_a = second, third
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
                if dlow is not None and ctx.needs_input_grad[-1]:
                    dda = gemm(dlow.T, act, cu_seqlens_k=lora_cu, tuned=False)
                del dr, act
            else:
                if grad is None:
                    grad, grad_lora = grad_lora, None
                assert grad is not None and second is not None
                codes, scales, dg, du = gated_mxfp8_backward(
                    pre,
                    second,
                    third,
                    grad,
                    cu,
                    ctx.activation,
                    grad_lora=grad_lora,
                    rounding=rounding,
                )
        with torch.profiler.record_function("Gate/up projection backward"):
            dgr, dgb = _factor_gradients(
                dg,
                gate_r,
                gate_b,
                lora_cu,
                input_grad=True,
                weight_grad=ctx.needs_input_grad[2],
            )
            dur, dub = _factor_gradients(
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
        return (dx, dlow, dgb, dub) + (None,) * 11 + (dda,)
