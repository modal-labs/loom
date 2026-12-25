"""Gate/up projections for frozen experts, BF16 training and MXFP8 training."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from ...numerics import DType
from ..activation.gated import _GatedNVFP4
from ..activation.gated_mxfp8_backward import (
    gated_mxfp8_replay_backward,
    launch_gated_backward,
)
from ..autograd import Function, FunctionCtx
from ..grouped_linear import factor_gradients
from ..quack import gemm
from .cute_mlp import (
    _add_expert_bias,
    _project,
    _project_bank,
    _values,
    expert_bias_grad,
    weight_grads,
)
from .lora import gate_deltas
from .peer.dispatch import dispatch_bf16, dispatch_packed, return_gate_grad
from .recompute import activate_and_save, expert_activation
from .routing.gather import gather_sum
from .routing.rows import DispatchRows, ExpertRoutes
from .torch_mlp import is_dense_weight, split_weight
from .weights.blockscaled import NativePeerWeight
from .weights.mxfp8_training import MXFP8TrainingWeight

if TYPE_CHECKING:
    from quack.gemm_config import GemmConfig

    from ...layers.moe_config import MoEActivation
    from .cute_mlp import ExpertWeight
    from .peer.native import NativePeerPlan
    from .peer.projection import PackedRows
    from .torch_mlp import DecodableWeight


class ExpertLoRA(NamedTuple):
    """Source projections and factors shared by gate/up and down."""

    shared: Tensor
    cu: Tensor
    gate_b: Tensor | None
    up_b: Tensor
    down_a: Tensor
    down_b: Tensor


class GateOutput(NamedTuple):
    """The activated rows and any intermediates the down projection can reuse."""

    act: Tensor
    reduced: Tensor | None = None
    preactivation: Tensor | None = None
    packed: PackedRows | None = None


def project_gate_up(
    x: Tensor,
    bank: ExpertWeight,
    cu: Tensor,
    routes: ExpertRoutes | None,
    activation: MoEActivation,
    save: DType | None,
    *,
    lora: ExpertLoRA | None,
    bias: Tensor | None,
    config: GemmConfig | None = None,
    expert_ids: Tensor | None = None,
    down_scales: Tensor | None = None,
) -> GateOutput:
    """Project and activate the expert rows for either local or peer routing.

    Return the activation and any down-A features, saved preactivation for
    router replay, and packed input for the down projection.
    """
    peer = routes.peer if routes is not None else None
    shared = lora.shared if lora is not None else None
    # A supplied expert ID vector means the caller uses a separate bias
    # operation, unless we can fuse the whole activation.
    fused_bias = bias if expert_ids is None else None
    if routes is None:
        pre = _project_bank(x, bank, cu, config)
    elif isinstance(bank, MXFP8TrainingWeight):
        pre = MXFP8GateUp.apply(x, routes, cu, bank, save)
    elif is_dense_weight(bank) and (
        bank.requires_grad or (peer is not None and peer.reload is not None)
    ):
        pre = BF16GateUp.apply(x, routes, cu, bank, fused_bias, config, save)
    else:
        args = x, shared, routes, cu, bank
        if FrozenGateUp.can_fuse(bank, routes, activation, save, bias):
            factors = lora[1:-1] if lora is not None else ()
            act, reduced, mixed = FrozenGateUp.apply(
                *args, bias, config, activation.value, save, *factors
            )
            return GateOutput(act, reduced, mixed)
        if peer is not None or (is_dense_weight(bank) and save is not None):
            pre, shared = FrozenGateUp.apply(*args, fused_bias, config)
        else:
            rows = DispatchRows.apply(
                x, routes.source // routes.topk, routes.dest, routes.topk
            )
            pre = _project_bank(rows, bank, cu, config)

    if bias is not None and expert_ids is not None:
        pre = _add_expert_bias(pre, bias, expert_ids, cu)
    deltas = down_a = None
    if lora is not None:
        assert shared is not None
        deltas = gate_deltas(shared, lora.gate_b, lora.up_b, lora.cu)
        down_a = lora.down_a
        if deltas[0] is not None and down_scales is not None:
            act, q, scales, outer = _GatedNVFP4.apply(
                pre, *deltas, activation.value, cu, down_scales
            )
            return GateOutput(act, packed=(q, scales, outer))
        # Keep one post-LoRA preactivation instead of both wide deltas.
        if peer is None and activation.gated and torch.is_grad_enabled():
            save = save or DType.BF16
    act, reduced = expert_activation(
        pre,
        activation.value,
        save,
        deltas=deltas,
        down_a=down_a,
        ends=(lora.cu if lora is not None else cu)[1:],
    )
    return GateOutput(act, reduced)


class _FrozenCtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        *tuple[Tensor, ...],
    ]
):
    load_bank: Callable[[], NativePeerWeight | Tensor] | None
    config: GemmConfig | None
    peer: NativePeerPlan | None
    topk: int
    activation: str | None


def _replay(
    ctx: _FrozenCtx,
    bank: NativePeerWeight,
    grad: Tensor | None,
    dlow: Tensor | None,
    cu: Tensor,
    pre: Tensor,
    scales: Tensor | None,
    adapter: list[Tensor],
) -> tuple[Tensor, Tensor, Tensor | None, *tuple[Tensor | None, ...]]:
    """Write the MXFP8 operand directly, adding BF16 outputs only for LoRA."""
    activation = ctx.activation
    assert activation is not None
    rounding = bank.activation_rounding()
    if not adapter:
        assert grad is not None
        return *launch_gated_backward(pre, scales, grad, cu, activation, rounding), None

    needs_grad = ctx.needs_input_grad
    gr, ur, offsets, gate_b, up_b, down_a = adapter
    dr = dda = None
    if dlow is not None:
        dlow = dlow.contiguous()
        dr = gemm(dlow, down_a, cu_seqlens_m=offsets, tuned=False)
    if grad is None:
        grad, dr = dr, None
    assert grad is not None
    codes, sf, dg, du, act = gated_mxfp8_replay_backward(
        pre,
        scales,
        grad,
        cu,
        activation,
        grad_lora=dr,
        rounding=rounding,
        reuse_grad_lora=dr is not None,
    )
    if dlow is not None and needs_grad[-1]:
        dda = gemm(dlow.T, act, cu_seqlens_k=offsets, tuned=False)
    del dr, act
    dgr, dgb = factor_gradients(
        dg, gr, gate_b, offsets, input_grad=True, weight_grad=needs_grad[-3]
    )
    dur, dub = factor_gradients(
        du, ur, up_b, offsets, input_grad=True, weight_grad=needs_grad[-2]
    )
    assert dgr is not None and dur is not None
    return codes, sf, torch.cat((dgr, dur), dim=-1), dgb, dub, dda


class FrozenGateUp(Function):
    """Project through frozen BF16 or block-scaled experts, with optional LoRA.

    Local and peer routes share the same backward pass. A plain projection
    returns the gate/up values and routed LoRA features. For checkpointed
    block-scaled SwiGLU, also apply the activation here so backward can write
    the MXFP8 gradient directly. That form returns the activation, its optional
    down-A projection and the saved preactivation for router replay.
    """

    @staticmethod
    def can_fuse(
        bank: ExpertWeight,
        routes: ExpertRoutes,
        activation: MoEActivation,
        save: DType | None,
        bias: Tensor | None,
    ) -> bool:
        if routes.peer is None and routes.topk == 1:
            return False  # No duplicate source rows to eliminate.
        if (
            save is None
            or not activation.gated
            or not isinstance(bank, NativePeerWeight)
        ):
            return False
        # Trainable and higher precision biases need the ordinary bias op.
        return bias is None or (
            not bias.requires_grad
            and bias.is_contiguous()
            and bias.dtype == torch.bfloat16
        )

    @staticmethod
    def forward(
        ctx: _FrozenCtx,
        x: Tensor,
        low: Tensor | None,
        routes: ExpertRoutes,
        cu: Tensor,
        bank: Tensor | DecodableWeight | NativePeerWeight,
        bias: Tensor | None,
        config: GemmConfig | None,
        activation: str | None = None,
        save: DType | None = None,
        offsets: Tensor | None = None,
        gate_b: Tensor | None = None,
        up_b: Tensor | None = None,
        down_a: Tensor | None = None,
    ) -> tuple[Tensor | None, ...]:
        ctx.config, ctx.activation = config, activation
        source, dest, _, ctx.peer = routes
        ctx.topk = routes.topk
        # Peer stores use the source slot directly. Local reductions need
        # the inverse permutation from router slots to expert rows.
        index = source if ctx.peer is not None else dest
        weight = None
        with torch.profiler.record_function("Gate/up projection"):
            if isinstance(bank, NativePeerWeight):
                ctx.load_bank = bank.for_backward()
                pre, shared = dispatch_packed(x, low, routes, cu, bank, bias)
            else:
                weight, decoder = split_weight(bank)
                ctx.load_bank = decoder.dequantize if decoder is not None else None
                if ctx.peer is None:
                    shared = low  # Local LoRA rows are already in expert order.
                    tokens = (source // ctx.topk).int()
                    pre = gemm(
                        x, _values(bank).mT, cu_seqlens_m=cu, A_idx=tokens, tuned=False
                    )
                else:
                    pre, shared, _ = dispatch_bf16(
                        x, low, routes, cu, _values(bank), bias
                    )
            if activation is None:
                ctx.save_for_backward(cu, index, weight, None, None)
                return pre, shared

            gate = up = reduced = None
            adapter = ()
            if gate_b is not None:
                assert (
                    shared is not None
                    and offsets is not None
                    and up_b is not None
                    and down_a is not None
                )
                gate_b, up_b, down_a = (v.to(x.dtype) for v in (gate_b, up_b, down_a))
                gr, ur = (v.contiguous() for v in shared.chunk(2, dim=-1))
                gate = gemm(gr, gate_b.mT, cu_seqlens_m=offsets, tuned=False)
                up = gemm(ur, up_b.mT, cu_seqlens_m=offsets, tuned=False)
                adapter = gr, ur, offsets, gate_b, up_b, down_a

        with torch.profiler.record_function("Expert activation"):
            if save not in (DType.BF16, DType.MXFP8):
                raise ValueError("activation replay requires BF16 or MXFP8 saves")
            act, mixed, scales = activate_and_save(pre, gate, up, activation, save)
            ctx.save_for_backward(cu, index, None, mixed, scales, *adapter)
            ctx.mark_non_differentiable(mixed)
            ctx.set_materialize_grads(False)
            if down_a is not None:
                reduced = gemm(act, down_a.mT, cu_seqlens_m=offsets, tuned=False)
            return act, reduced, mixed

    @staticmethod
    def backward(
        ctx: _FrozenCtx, grad: Tensor | None, dlow: Tensor | None, _mixed: None = None
    ) -> tuple[Tensor | None, ...]:
        cu, index, weight, pre, scales, *adapter = ctx.saved_tensors
        bank = ctx.load_bank() if ctx.load_bank is not None else weight
        assert bank is not None
        factors = ()
        if pre is not None:
            assert isinstance(bank, NativePeerWeight)
            with torch.profiler.record_function(
                "Expert activation backward and MXFP8 cast"
            ):
                grad, scales, dlow, *factors = _replay(
                    ctx, bank, grad, dlow, cu, pre, scales, adapter
                )

        with torch.profiler.record_function("Gate/up projection backward"):
            assert grad is not None
            grad = grad.contiguous()
            db = None
            if ctx.peer is None:
                if isinstance(bank, NativePeerWeight):
                    assert scales is not None
                    rows = bank.project_adjoint((grad, scales), cu)
                else:
                    rows = _project(grad, bank, cu, ctx.config)
                dx = gather_sum(rows, index, ctx.topk)
            else:
                dx, dlow = return_gate_grad(
                    grad, cu, index, bank, ctx.peer, dlow, scales
                )
                if ctx.needs_input_grad[5]:
                    db = expert_bias_grad(grad, cu)
        # Only the fused call has extra activation options and LoRA inputs.
        unused = len(ctx.needs_input_grad) - 6 - len(factors)
        return dx, dlow, None, None, None, db, *(None,) * unused, *factors


class _BF16Ctx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]):
    checkpoint: bool
    config: GemmConfig | None
    peer: NativePeerPlan | None
    topk: int


class BF16GateUp(Function):
    """Train BF16 expert weights without expert LoRA.

    The weight gradient needs the input for each route. With route checkpointing
    we keep one row per token and gather it again in backward, locally or over
    NVLink. Otherwise we reuse the rows gathered in forward.
    """

    @staticmethod
    def forward(
        ctx: _BF16Ctx,
        x: Tensor,
        routes: ExpertRoutes,
        cu: Tensor,
        bank: Tensor,
        bias: Tensor | None,
        config: GemmConfig | None,
        save: DType | None,
    ) -> Tensor:
        source, dest, _, ctx.peer = routes
        ctx.topk = routes.topk
        ctx.checkpoint = routes.checkpoint(save)
        ctx.config = config
        weight = bank
        if ctx.peer is None:
            rows = x.index_select(0, source // ctx.topk)
            pre = _project(rows, bank.mT, cu, config)
        else:
            pre, _, rows = dispatch_bf16(x, None, routes, cu, bank, bias)
            if ctx.peer.reload is not None:
                weight = ctx.peer.reload.gate_up
        save_rows = ctx.needs_input_grad[3]
        ctx.save_for_backward(
            cu,
            source if ctx.peer is not None else dest,
            weight,
            (x if ctx.checkpoint else rows) if save_rows else None,
            source if ctx.peer is None and ctx.checkpoint and save_rows else None,
        )
        return pre

    @staticmethod
    def backward(ctx: _BF16Ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        cu, index, weight, rows, source = ctx.saved_tensors
        grad = grad.contiguous()
        dx = dw = db = None
        if ctx.peer is None:
            if ctx.needs_input_grad[0]:
                dx = gather_sum(_project(grad, weight, cu, ctx.config), index, ctx.topk)
            if rows is not None:
                if source is not None:
                    rows = rows.index_select(0, source // ctx.topk)
                dw = gemm(grad.T, rows, cu_seqlens_k=cu, tuned=False)
        else:
            from .peer.nvlink import regather_rows

            if ctx.peer.reload is not None:
                weight = ctx.peer.reload.load(weight)
            dx, _ = return_gate_grad(grad, cu, index, weight, ctx.peer)
            if ctx.checkpoint and rows is not None:
                rows = regather_rows(rows, index, topk=ctx.topk, plan=ctx.peer.route)
            dw, db = weight_grads(grad, rows, cu, ctx.needs_input_grad[4])
        return dx, None, None, dw, db, None, None


class MXFP8GateUp:
    """Train expert master weights with MXFP8 GEMMs and no expert LoRA.

    Checkpointed routes can pack a token once before its experts gather it.
    Backward rebuilds the weight-gradient input from the original BF16 tokens
    because its scaling groups follow expert boundaries.
    """

    @staticmethod
    def apply(
        x: Tensor,
        routes: ExpertRoutes,
        cu: Tensor,
        bank: MXFP8TrainingWeight,
        save: DType | None,
    ) -> Tensor:
        if routes.peer is not None or routes.checkpoint(save):
            return bank.project(x, cu, routes=routes)
        source, dest, _, _ = routes
        rows = DispatchRows.apply(x, source // routes.topk, dest, routes.topk)
        return bank.project(rows, cu)
