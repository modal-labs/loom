"""Project expert activations back to hidden width and combine in router order."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from ...layers.moe_config import MoEActivation
from ...numerics import DType
from ..activation.gated import gated_activation
from ..autograd import Function, FunctionCtx
from ..blockscaled.rows import cast_mxfp8_rows
from ..grouped_linear import FactorProjection, shared_adapter_linear
from .capture import project_down_lora
from .cute_mlp import (
    _add_expert_bias,
    _ExpertProjection,
    _project_bank,
    _values,
    expert_bias_grad,
    weight_grads,
)
from .peer.nvlink import (
    gather_dy,
    gather_replay_gradients,
    score_gradients,
    use_grouped_pulls,
)
from .peer.projection import PackedRows, project, scatter
from .routing.gather import gather_sum
from .routing.rows import CombineRows, ExpertOutputNorm, ExpertRoutes
from .torch_mlp import ReloadableWeight, is_native_weight, split_weight
from .weights.blockscaled import NativePeerWeight
from .weights.mxfp8_training import MXFP8ProjectionState, MXFP8TrainingWeight

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.gemm_config import GemmConfig

    from .cute_mlp import ExpertWeight
    from .gate_up import ExpertLoRA, GateOutput
    from .peer.native import NativePeerPlan
    from .peer.nvlink import PeerPlan
    from .torch_mlp import DecodableWeight


def _replay_down(
    down: ExpertWeight,
    routes: ExpertRoutes | None,
    save: DType | None,
    gate: GateOutput,
    activation: MoEActivation,
    lora: ExpertLoRA | None,
    output_norm: ExpertOutputNorm | None,
) -> bool:
    """Decide whether to regenerate unweighted outputs for the router gradient."""
    if routes is None or save is None:
        return False
    narrow = down.shape[-1] < down.shape[-2]
    if output_norm is not None:
        # Replay the projection and norm instead of saving wide FP32 rows.
        return narrow
    peer = routes.peer
    if peer is None:
        return narrow and routes.scores.requires_grad
    if not peer.replay_down:
        return False
    if isinstance(down, NativePeerWeight):
        # A frozen gated expert can reuse its packed input. With LoRA we also
        # need the activation replay path that saved the post-adapter values.
        return activation.gated and (lora is None or gate.preactivation is not None)
    if isinstance(down, MXFP8TrainingWeight):
        return narrow and peer.checkpoint_routes
    return narrow and (
        isinstance(down, ReloadableWeight)
        or (
            isinstance(down, Tensor)
            and (not down.requires_grad or peer.checkpoint_routes)
        )
    )


class _DownLoRA(NamedTuple):
    """Keep just the down factors and optional precomputed A projection for replay."""

    a: Tensor
    b: Tensor
    cu: Tensor
    reduced: Tensor | None

    def project(self, x: Tensor) -> tuple[Tensor, Tensor]:
        low = self.reduced
        if low is None:
            low = FactorProjection.apply(x.contiguous(), self.a, self.cu)
        if self.b.ndim == 2:
            return low, project_down_lora(low, self.b)
        return low, shared_adapter_linear(low, self.b, self.cu)


def _project_rows(
    x: Tensor,
    bank: ExpertWeight,
    cu: Tensor,
    adapter: _DownLoRA | None,
    bias: Tensor | None,
    config: GemmConfig | None,
    expert_ids: Tensor | None,
) -> Tensor:
    """Project in expert order, fusing a single LoRA residual into a dense GEMM."""
    residual = None
    if adapter is not None:
        _, residual = adapter.project(x)
        if adapter.b.ndim == 2 and bias is None and not is_native_weight(bank):
            return _ExpertProjection.apply(x, bank, cu, config, residual)
    out = _project_bank(x, bank, cu, config)
    if bias is not None:
        assert expert_ids is not None
        out = _add_expert_bias(out, bias, expert_ids, cu)
    return out if residual is None else out + residual


class _CombinePeerCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    plan: PeerPlan


class _CombinePeerRows(Function):
    """Return expert rows that need a local operation after the down projection."""

    @staticmethod
    def forward(
        ctx: _CombinePeerCtx,
        rows: Tensor,
        scores: Tensor,
        source: Tensor,
        dest: Tensor | None,
        plan: PeerPlan,
    ) -> Tensor:
        ctx.plan = plan
        ctx.save_for_backward(source, scores, rows)
        if dest is None:
            # During replay the score dots only need the expert-local rows.
            return rows
        plan.stage(rows)
        return gather_sum(
            rows, dest.flatten(), scores.size(1), scores, peer_pointers=plan.pointers
        )

    @staticmethod
    def backward(ctx: _CombinePeerCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        source, scores, rows = ctx.saved_tensors
        plan = ctx.plan
        plan.stage(grad.contiguous(), scores)
        dy = torch.empty_like(rows)
        ds = gather_replay_gradients(plan, source, scores, dy, rows)
        return dy, ds, None, None, None


def project_down(
    gate: GateOutput,
    down: ExpertWeight,
    cu: Tensor,
    routes: ExpertRoutes | None,
    activation: MoEActivation,
    save: DType | None,
    *,
    lora: ExpertLoRA | None,
    bias: Tensor | None,
    output_norm: ExpertOutputNorm | None = None,
    config: GemmConfig | None = None,
    expert_ids: Tensor | None = None,
) -> Tensor:
    """Project and mix the selected experts, or return sorted rows without routes.

    PeerDown scatters directly to token owners unless the full expert output
    must be normalized first. All paths sum outputs in router order.
    """
    act, low, pre, packed = gate
    replay = _replay_down(down, routes, save, gate, activation, lora, output_norm)
    peer = routes.peer if routes is not None else None
    adapter = None
    if lora is not None:
        b = lora.down_b
        if replay and (peer is None or output_norm is not None) and b.ndim == 3:
            # A later layer can overwrite stacked factors in the shared graph buffer.
            b = b.clone()
        adapter = _DownLoRA(lora.down_a, b, lora.cu, low)

    if routes is not None and peer is not None and output_norm is None:
        reduced, residual = (
            adapter.project(act) if adapter is not None else (None, None)
        )
        saved = ()
        if replay:
            # A missing input tells the projection to save its exact packed
            # operand. BF16 preactivations can reproduce it without rounding.
            operand = act
            if isinstance(down, NativePeerWeight):
                operand = pre if save == DType.BF16 and adapter is not None else None
            down_b = adapter.b if adapter is not None else None
            if down_b is not None and down_b.ndim == 3:
                down_b = down_b.detach().to(act.dtype)
            offsets = adapter.cu if adapter is not None else None
            saved = reduced, down_b, offsets, operand
        mx = None
        if isinstance(down, MXFP8TrainingWeight):
            mx = MXFP8ProjectionState(down)
            down = down.master
            if bias is not None:
                bias = bias.to(act.dtype).contiguous()
        return PeerDown.apply(
            act,
            residual,
            routes.scores,
            down,
            bias,
            cu,
            routes,
            packed,
            activation.value,
            saved,
            mx,
        )

    def project_local(x: Tensor, bank: ExpertWeight) -> Tensor:
        out = _project_rows(x, bank, cu, adapter, bias, config, expert_ids)
        return output_norm(out, cu[1:]) if output_norm is not None else out

    if routes is None:
        return project_local(act, down)

    source, dest, scores = routes.source, routes.dest, routes.scores
    destination: Tensor | None = dest
    # Pass trainable weights through checkpoint for saved-tensor hooks. A
    # borrowed FSDP all-gather must instead be reloaded during recomputation.
    weight: ExpertWeight | None = down
    wrap = reload = None
    if replay and isinstance(down, MXFP8TrainingWeight):
        weight = down.master
        wrap = partial(
            MXFP8TrainingWeight, grad_key=down.grad_key, replicas=down.replicas
        )
    elif replay and isinstance(down, NativePeerWeight) and down.reload is not None:
        weight, reload = None, down.reload

    def project_and_combine(x: Tensor, bank: ExpertWeight | None) -> Tensor:
        if wrap is not None:
            assert isinstance(bank, Tensor)
            bank = wrap(bank)
        elif bank is None:
            assert reload is not None
            bank = borrowed if borrowed is not None else reload()

        out = project_local(x, bank)
        if peer is not None:
            return _CombinePeerRows.apply(out, scores, source, destination, peer.route)
        assert destination is not None
        return CombineRows.apply(out, source, destination, scores)

    if not replay:
        return project_and_combine(act, down)

    from torch.utils.checkpoint import checkpoint

    borrowed = down if reload is not None else None
    y = checkpoint(
        project_and_combine, act, weight, use_reentrant=False, preserve_rng_state=False
    )
    # Release any FSDP all-gather borrowed by the original forward.
    borrowed = None
    if peer is not None:
        # Backward replays the local projection without another NVLink exchange.
        destination = None
    return y


def _down_operands(
    rows: Tensor | PackedRows,
    cu: Tensor,
    bank: NativePeerWeight | Tensor,
) -> tuple[Tensor | PackedRows, Tensor | BlockScaledOperand]:
    """Reuse the exact packed activation on replay to preserve FP4 rounding."""
    if isinstance(bank, Tensor):
        return rows, bank.mT
    if isinstance(rows, Tensor):
        rows = bank.pack_rows(rows, cu)
    return rows, bank.forward_operand


def _replay_down_grad(
    ctx: _PeerDownCtx,
    grad: Tensor,
    scores: Tensor,
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight | Tensor,
    replay: tuple[Tensor | None, ...],
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """Replay W2 on its expert owner. Only a scalar per route travels back."""
    reduced, down_b, lora_cu, bias, operand, scales, outer = replay
    assert operand is not None
    plan = ctx.plan
    route = plan.route
    route.stage(grad, scores)
    residual = None
    if down_b is not None:
        assert reduced is not None
        if down_b.ndim == 2:
            residual = F.linear(reduced, down_b)
        else:
            assert lora_cu is not None
            residual = shared_adapter_linear(reduced, down_b, lora_cu)
    dy = (
        residual
        if residual is not None
        else grad.new_empty((source.numel(), plan.hidden))
    )
    # During replay we only need the unweighted row until its score dot.
    # Reuse the same storage for the LoRA residual, W2 output and then dY.
    vx = vs = None
    if ctx.mx is not None:
        assert isinstance(bank, Tensor)
        inputs, weight, vx, vs = ctx.mx.pack_down(
            operand, bank, cu, save_vertical=ctx.needs_input_grad[3]
        )
    else:
        rows: Tensor | PackedRows = operand
        if scales is not None:
            rows = operand, scales, outer
        elif isinstance(bank, NativePeerWeight):
            rows = gated_activation(operand, activation=ctx.activation)
        inputs, weight = _down_operands(rows, cu, bank)
        del rows
    project(inputs, weight, cu, dy, residual=residual, bias=bias)
    del inputs, weight
    ds = gather_replay_gradients(route, source, scores, dy, dy)
    return dy, ds, vx, vs


class _PeerDownCtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        *tuple[Tensor | None, ...],
    ]
):
    activation: str
    load_bank: Callable[[], NativePeerWeight | Tensor] | None
    plan: NativePeerPlan
    mx: MXFP8ProjectionState | None


class PeerDown(Function):
    """Write each route into its token owner's buffer for a local weighted sum.

    The token owner can save the unweighted rows for dScores. When replay
    is cheaper, the expert owner recomputes the rows and returns scalar dots.
    """

    @staticmethod
    def forward(
        ctx: _PeerDownCtx,
        act: Tensor,
        residual: Tensor | None,
        scores: Tensor,
        bank: Tensor | DecodableWeight | NativePeerWeight,
        bias: Tensor | None,
        cu: Tensor,
        routes: ExpertRoutes,
        packed: PackedRows | None,
        activation: str,
        replay: tuple[Tensor | None, ...],
        mx: MXFP8ProjectionState | None,
    ) -> Tensor:
        plan = routes.peer
        assert plan is not None
        saved_weight = None
        ctx.mx = mx
        rows = act if ctx.needs_input_grad[3] else None
        scales = None
        if mx is not None:
            assert isinstance(bank, Tensor) and residual is None
            # Backward reads the trainable codes directly, including after FSDP.
            saved_weight, ctx.load_bank = bank, None
            inputs, weight, rows, scales = mx.pack_down(
                act, bank, cu, save_vertical=ctx.needs_input_grad[3] and not replay
            )
        else:
            inputs, weight = _down_operands(
                packed if packed is not None else act,
                cu,
                bank if isinstance(bank, NativePeerWeight) else _values(bank),
            )
            if isinstance(bank, NativePeerWeight):
                ctx.load_bank = bank.for_backward()
            else:
                # Only frozen packed weights need a decoder on replay.
                saved_weight, decoder = split_weight(bank)
                ctx.load_bank = decoder.dequantize if decoder is not None else None
        out = scatter(
            inputs, weight, cu, routes.source, plan, residual=residual, bias=bias
        )
        del weight
        if replay:
            reduced, down_b, lora_cu, saved_input = replay
            # Reconstructing from MXFP8 can change FP4 rounding and hence dScores.
            # For these rows keep the exact operand used in forward.
            if saved_input is None:
                assert isinstance(inputs, tuple)
                replay = reduced, down_b, lora_cu, bias, *inputs
            else:
                replay = reduced, down_b, lora_cu, bias, saved_input, None, None
        del inputs
        # Even a frozen router can propagate score gradients to earlier adapters.
        # Either keep each unweighted output or regenerate it from the gate/up save.
        saved = (
            out.new_empty((scores.numel(), plan.hidden))
            if ctx.needs_input_grad[2] and not replay
            else None
        )
        y = gather_sum(out, None, plan.topk, scores, snapshot=saved)
        ctx.save_for_backward(
            scores,
            routes.source,
            cu,
            saved,
            plan.reload.down if plan.reload is not None else saved_weight,
            rows,
            scales,
            *replay,
        )
        ctx.activation = activation
        ctx.plan = plan
        return y

    @staticmethod
    def backward(ctx: _PeerDownCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        tensors = ctx.saved_tensors
        scores, source, cu, saved, weight, rows, scales = tensors[:7]
        replay = tensors[7:]
        del tensors
        # Drop the unweighted outputs after the score dot, before the gradient
        # GEMMs. Autograd keeps its references when retain_graph is requested.
        ctx.maybe_clear_saved_tensors()
        with torch.profiler.record_function("Down projection backward"):
            plan = ctx.plan
            residual_grad = ctx.needs_input_grad[1]
            if plan.reload is not None:
                assert weight is not None
                bank = plan.reload.load(weight)
            else:
                bank = ctx.load_bank() if ctx.load_bank is not None else weight
            assert bank is not None
            grad = grad.contiguous()
            if replay:
                dy, ds, vx, vs = _replay_down_grad(
                    ctx, grad, scores, source, cu, bank, replay
                )
                if ctx.mx is not None:
                    rows, scales = vx, vs
            else:
                route = plan.route
                route.stage(grad, scores)
                ds = score_gradients(grad, scores, saved)
                del saved
                dy = grad.new_empty((source.numel(), plan.hidden))
                if isinstance(bank, NativePeerWeight) and not use_grouped_pulls(
                    route, source, plan.topk, plan.hidden
                ):
                    # Gather and cast in one pass. LoRA still needs the BF16 rows.
                    packed = cast_mxfp8_rows(
                        dy,
                        cu,
                        gather=(
                            route.pointers,
                            route.weight_pointers,
                            source,
                            plan.topk,
                        ),
                        rounding=bank.activation_rounding(),
                    )
                    da = bank.project_adjoint(packed, cu)
                    return (da, dy if residual_grad else None, ds) + (None,) * 8
                gather_dy(route, source, plan.topk, dy)
            if ctx.mx is not None:
                assert isinstance(bank, Tensor)
                da, dw = ctx.mx.gradients(
                    dy,
                    cu,
                    bank,
                    rows,
                    scales,
                    need_dx=ctx.needs_input_grad[0],
                    need_dw=ctx.needs_input_grad[3],
                )
                db = expert_bias_grad(dy, cu) if ctx.needs_input_grad[4] else None
            elif isinstance(bank, Tensor):
                da = (
                    F.grouped_mm(dy, bank, offs=cu[1:])
                    if dy.size(0)
                    else dy.new_empty((0, bank.size(-1)))
                )
                dw, db = weight_grads(dy, rows, cu, ctx.needs_input_grad[4])
            else:
                da = bank.project_adjoint(dy, cu)
                dw = db = None
            return da, dy if residual_grad else None, ds, dw, db, *(None,) * 6
