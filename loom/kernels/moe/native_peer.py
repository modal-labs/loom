"""Pipelined expert projections with direct NVLink reads and return stores."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...layers.moe import _project_source
from ...layers.moe_config import MoEActivation
from ...numerics import DType
from ..autograd import Function, FunctionCtx
from ..lora import lora_linear
from ..rounding_rng import RoundingReservation, SeedGenerator
from ..triton_utils import next_power_of_2
from .activation import _GatedNVFP4, gated_activation
from .bf16_peer import BF16GateUp, weight_grads
from .blockscaled import (
    NativeNVFP4Weight,
    NativePeerWeight,
    _project,
)
from .cute_mlp import _FactorProjection, _values
from .fp8_block import FP8BlockWeight
from .grouped_linear import shared_adapter_linear
from .inkling_quant import InklingPackedWeight
from .nvfp4_peer_scatter import PackedDown, scatter_down, scatter_packed_down
from .nvlink import (
    PeerPlan,
    _dots,
    _grid,
    _pull_sum,
    _pull_weighted_dy,
    peer_routes,
    prepare_peer_plan,
)
from .peer_pipeline import DEFAULT_GATE_CHUNK_ROWS
from .peer_rows import pack_source_rows
from .peer_slots import PeerSlots
from .placement import Placement, row_bound
from .scatter_gemm import scatter_bf16
from .torch_mlp import ReloadableWeight

if TYPE_CHECKING:
    from ...layers.moe_graphs import MoECapture
    from .replicas import ExpertReload

PeerBank = (
    Tensor | ReloadableWeight | InklingPackedWeight | FP8BlockWeight | NativePeerWeight
)


@dataclass
class NativePeerPlan:
    _route: PeerPlan | None
    _slots: PeerSlots | None
    tokens: int
    topk: int
    hidden: int
    experts_per_rank: int
    rank: int
    projection_stream: torch.cuda.Stream
    rounding_rng: SeedGenerator
    compute: DType | None = None
    stochastic_rounding: bool = True
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS
    align_experts: bool = False
    save_preactivation: DType | None = None
    replay_down: bool = True
    checkpoint_routes: bool = False
    reload: ExpertReload | None = None
    _owns_workspace: bool = True
    capture: MoECapture | None = None

    @property
    def route(self) -> PeerPlan:
        if self._route is None or (
            self._slots is not None and self._slots.owner is None
        ):
            raise RuntimeError("the native peer plan has been closed")
        return self._route

    @property
    def slots(self) -> PeerSlots:
        if self._slots is None:
            raise ValueError("expert scatter requires a workspace with return slots")
        return self._slots

    @property
    def regather_inputs(self) -> bool:
        # Whole-layer replay already performs a second dispatch.
        return (
            self.save_preactivation is not None
            and self.checkpoint_routes
            and self.topk > 1
        )

    def for_tokens(self, tokens: int) -> NativePeerPlan:
        """Borrow the workspace for one forward and its eventual backward.

        The source count can differ across ranks. All ranks keep the same
        physical buffer strides and the same upper bound from preparation.
        The original plan owns all collective allocations.
        """
        from copy import copy

        route = self.route
        limit = route.max_slots // self.topk
        if not 1 <= tokens <= limit:
            raise ValueError(f"expected 1 to {limit} source tokens per EP rank")
        # Autograd retains this view. Never resize a live plan or re-register
        # peer allocations when a subsequent layer or microbatch changes shape.
        view = copy(self)
        view.tokens = tokens
        view._owns_workspace = False
        view._route = copy(route)
        return view

    def reserve_activation_grad(self, num_values: int) -> RoundingReservation | None:
        """Allocate draws in backward so forward checkpoint recomputation is RNG-free."""
        if not self.stochastic_rounding:
            return None
        if self.capture is not None:
            return self.rounding_rng.reserve_rounding_prefix(
                num_values, self.tokens, self.capture.max_tokens
            )
        return self.rounding_rng.reserve_rounding(num_values)

    def close(self) -> None:
        """Release peer memory collectively after all backwards and graph replays."""
        if self._owns_workspace and self._slots is not None:
            self._slots.close()
        self._route = None


def prepare_native_peer_moe(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    tokens: int,
    topk: int,
    hidden: int,
    experts_per_rank: int,
    rank: int,
    mxfp8_training: bool | None = None,
    align_experts: bool = False,
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS,
    compute: DType | None = None,
    stochastic_rounding: bool = True,
    rounding_rng: SeedGenerator | None = None,
) -> NativePeerPlan:
    """Allocate scratch for one NVLink fabric and a bounded incoming row count.

    Prepare the same maximum tokens per rank on every peer. Call for_tokens
    with the actual source count for each variable-length microbatch.
    Use the plan in the same order on all ranks. Independent concurrent streams
    need their own plans and EP process groups.
    Pass a rank-local generator shared across layers to checkpoint its cursor.
    """
    if min(tokens, topk, experts_per_rank, rank, hidden) < 1 or hidden % 32 or rank % 8:
        raise ValueError("expected positive dimensions, H % 32 == 0, rank % 8 == 0")
    if gate_chunk_rows is not None and gate_chunk_rows < 1:
        raise ValueError("gate_chunk_rows must be positive or None")
    capacity = row_bound(tokens * topk, experts_per_rank, 128 if align_experts else 1)
    if capacity >= 2**31:
        raise ValueError("incoming expert rows must fit signed int32 offsets")
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    if rounding_rng is None:
        seed = int(torch.empty((), dtype=torch.int64, device="cpu").random_().item())
        rounding_rng = SeedGenerator(seed ^ dist.get_rank(), device)
    elif rounding_rng.device != device:
        raise ValueError("rounding_rng must be on the peer plan's CUDA device")
    # Only trainable MXFP8 stages wide returns. Native kernels scatter into
    # PeerSlots and stage two narrow LoRA gradients per route. When the bank
    # type varies across layers, reserve both buffers.
    can_pull = compute in (None, DType.MXFP8) and mxfp8_training is not False
    can_scatter = compute != DType.MXFP8 or mxfp8_training is not True
    width = hidden + 2 * rank
    staging = capacity
    if not can_pull:
        staging = max(tokens, triton.cdiv(capacity * 2 * rank, width))
    route = prepare_peer_plan(
        group,
        device,
        max_rows=staging,
        max_routes=capacity,
        max_width=width,
        max_slots=tokens * topk,
    )
    slots = None
    if can_scatter:
        # Padded experts can exceed the number of physical return slots.
        rows_per_peer = max(
            tokens * topk, triton.cdiv(capacity, dist.get_world_size(group))
        )
        slots = PeerSlots(group, device, rows_per_peer, hidden)
    return NativePeerPlan(
        route,
        slots,
        tokens,
        topk,
        hidden,
        experts_per_rank,
        rank,
        torch.cuda.Stream(device),
        rounding_rng,
        compute=compute,
        stochastic_rounding=stochastic_rounding,
        align_experts=align_experts,
        gate_chunk_rows=gate_chunk_rows,
        # Avoid another NVLink exchange for small batches. At 512 MiB per
        # buffer, two saved route tensors already cost 40 GiB over 40 layers.
        # All ranks must decide from the same workspace capacity.
        checkpoint_routes=2 * tokens * topk * hidden >= (512 << 20),
    )


def _dispatch_gate_up(
    x: Tensor,
    low: Tensor,
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    plan: NativePeerPlan,
    bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    from .peer_gate import gather_gate_up

    route = plan.route
    route.synchronize()
    pack_source_rows(x.contiguous(), bank.weight_format, route)
    if low.size(1):
        main = torch.cuda.current_stream(x.device)
        main.wait_stream(plan.projection_stream)
        low.record_stream(main)
    offset = route.max_rows * plan.hidden
    route.buffers[0][0][offset : offset + low.numel()].copy_(low.reshape(-1))
    route.synchronize()
    local_low = low.new_empty((source.numel(), low.size(1)))
    pre = gather_gate_up(
        source,
        cu,
        bank,
        route,
        plan.topk,
        local_low=local_low if low.size(1) else None,
        bias=bias,
        gather_stream=plan.projection_stream,
        chunk_rows=plan.gate_chunk_rows,
    )
    return pre, local_low


def _return_gate_grad(
    grad: Tensor,
    scales: Tensor | None,
    dlow: Tensor,
    cu: Tensor,
    dest: Tensor,
    slots: Tensor,
    bank: NativePeerWeight | Tensor,
    plan: NativePeerPlan,
) -> tuple[Tensor, Tensor]:
    from .mxfp8_peer_scatter import scatter_input_grad

    route = plan.route
    rounding = (
        plan.reserve_activation_grad(grad.numel())
        if scales is None and not isinstance(bank, Tensor)
        else None
    )
    table, _ = plan.slots.buffers()
    route.synchronize()
    if isinstance(bank, Tensor):
        scatter_bf16(grad, cu, bank.mT, slots, table)
    else:
        scatter_input_grad(
            grad,
            cu,
            bank,
            slots,
            table,
            scales=scales,
            rounding=rounding,
            weight_rng=plan.rounding_rng,
        )
    route.buffers[0][0][: dlow.numel()].copy_(dlow.reshape(-1))
    route.synchronize()
    dx = dlow.new_empty((plan.tokens, plan.hidden))
    _consume_slots(plan, dx)
    if not dlow.size(1):
        return dx, dlow.new_empty((plan.tokens, 0))
    return dx, _sum_peer_rows(route.pointers, dest, dlow.size(1), plan)


class _PeerGateUpCtx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]):
    load_bank: Callable[[], NativePeerWeight]
    plan: NativePeerPlan
    activation: str | None


class _PeerGateUp(Function):
    @staticmethod
    def forward(
        ctx: _PeerGateUpCtx,
        x: Tensor,
        low: Tensor,
        source: Tensor,
        dest: Tensor,
        slots: Tensor,
        cu: Tensor,
        bank: NativePeerWeight,
        plan: NativePeerPlan,
        bias: Tensor | None,
        activation: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        pre, local_low = _dispatch_gate_up(x, low, source, cu, bank, plan, bias)
        ctx.activation = activation
        saved = scales = None
        if activation is not None:
            from .recompute import activate_and_save

            assert plan.save_preactivation is not None
            pre, saved, scales = activate_and_save(
                pre, None, None, activation, plan.save_preactivation
            )
        ctx.save_for_backward(cu, dest, slots, saved, scales)
        ctx.load_bank, ctx.plan = bank.for_backward(), plan
        return pre, local_low

    @staticmethod
    def backward(
        ctx: _PeerGateUpCtx, dpre: Tensor, dlow: Tensor
    ) -> tuple[Tensor | None, ...]:
        cu, dest, slots, saved, saved_scales = ctx.saved_tensors
        # Reserve owner weight draws before activation draws in both gate paths.
        bank = ctx.load_bank()
        scales = None
        if saved is not None:
            # Frozen experts can write the activation adjoint straight to the
            # MXFP8 operand consumed by the return scatter.
            from .gated_mxfp8_backward import _launch_gated_backward

            assert ctx.activation is not None
            rounding = ctx.plan.reserve_activation_grad(saved.numel())
            dpre, scales = _launch_gated_backward(
                saved, saved_scales, dpre, cu, ctx.activation, rounding
            )
        with torch.profiler.record_function("Gate/up projection backward"):
            dx, dshared = _return_gate_grad(
                dpre.contiguous(),
                scales,
                dlow,
                cu,
                dest,
                slots,
                bank,
                ctx.plan,
            )
            return (dx, dshared) + (None,) * (len(ctx.needs_input_grad) - 2)


def _sum_peer_rows(
    pointers: Tensor, dest: Tensor, width: int, plan: NativePeerPlan
) -> Tensor:
    out = torch.empty((plan.tokens, width), device=dest.device, dtype=torch.bfloat16)
    _pull_sum[_grid(*out.shape)](
        pointers, dest, dest, out, out, width, plan.topk, False, False, 512, num_warps=8
    )
    return out


@triton.jit
def _consume(
    Y: tl.tensor,
    Scores: tl.tensor,
    Out: tl.tensor,
    Snapshot: tl.tensor,
    K: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    WEIGHT: tl.constexpr,
    SAVE: tl.constexpr,
) -> None:
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, next_power_of_2(K))
    offset = (t * K + k[:, None]) * H + h[None, :]
    valid = (k[:, None] < K) & (h[None, :] < H)
    y = tl.load(Y + offset, valid, 0)
    if SAVE:
        tl.store(Snapshot + offset, y, valid)
    values = y.to(tl.float32)
    if WEIGHT:
        values *= tl.load(Scores + t * K + k, k < K, 0)[:, None]
    tl.store(Out + t * H + h, tl.sum(values, 0), h < H)


def _consume_slots(
    plan: NativePeerPlan,
    out: Tensor,
    scores: Tensor | None = None,
    saved: Tensor | None = None,
) -> None:
    tile = min(1024, next_power_of_2(plan.hidden))
    _consume[(plan.tokens, triton.cdiv(plan.hidden, tile))](
        plan.slots.owner,
        scores,
        out,
        saved,
        plan.topk,
        plan.hidden,
        tile,
        scores is not None,
        saved is not None,
        num_warps=4,
    )


@triton.jit
def _return_slots(
    Source: tl.tensor,
    Slots: tl.tensor,
    rows: tl.tensor,
    stride: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    source = tl.load(Source + i, i < rows, -1)
    slot = (source >> 32) * stride + (source & 0xFFFFFFFF)
    tl.store(Slots + i, tl.where(source < 0, -1, slot).to(tl.int32), i < rows)


@triton.jit
def _gather_and_dot(
    GradPtrs: tl.tensor,
    WeightPtrs: tl.tensor,
    ScoreGradPtrs: tl.tensor,
    Source: tl.tensor,
    Values: tl.tensor,
    Dy: tl.tensor,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    ORDERED: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # One expert row owns exactly one score gradient on the token owner.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    route = tl.load(Source + row)
    valid = route >= 0
    route = tl.maximum(route, 0)
    peer = route >> 32
    slot = route & 0xFFFFFFFF
    weights = tl.load(WeightPtrs + peer).to(tl.pointer_type(tl.float32))
    ds = tl.load(ScoreGradPtrs + peer).to(tl.pointer_type(tl.float32))
    weight = tl.load(weights + slot, valid, 0.0)
    base = tl.load(GradPtrs + peer).to(tl.pointer_type(tl.bfloat16))
    base = tl.multiple_of(base, 16)
    grad = tl.load(base + (slot // TOPK) * H + col, valid & (col < H), 0.0).to(
        tl.float32
    )
    value = tl.load(Values + row * H + col, valid & (col < H), 0.0).to(tl.float32)
    tl.store(Dy + row * H + col, grad * weight, col < H)
    product = grad * value
    if ORDERED:
        product = product.to(tl.bfloat16).to(tl.float32)
    tl.store(ds + slot, tl.sum(product, axis=0), valid)


def _replay_down_grad(
    plan: NativePeerPlan,
    grad: Tensor,
    scores: Tensor,
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight | Tensor,
    ordered: bool,
    activation: str,
    reduced: Tensor | None,
    down_b: Tensor | None,
    lora_cu: Tensor | None,
    bias: Tensor | None,
    operand: Tensor,
    scales: Tensor | None,
    outer: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Replay W2 on its expert owner. Only a scalar per route travels back."""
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
    if source.numel():
        # Staging dY fences the previous peer accesses. Reuse the idle local
        # return slots for W2 replay until the barrier after the score dots.
        _, owner = plan.slots.buffers()
        values = (
            owner[: source.numel()]
            if source.numel() <= owner.size(0)
            else torch.empty_like(dy)
        )
        if isinstance(bank, Tensor) and bias is not None:
            # Match the forward order of BF16 rounding, bias and residual.
            slots = torch.arange(
                source.numel(), device=values.device, dtype=torch.int32
            )
            scatter_bf16(operand, cu, bank, slots, values, residual, bias.detach())
        elif isinstance(bank, Tensor):
            from ..quack import bf16_residual

            bf16_residual(
                operand,
                bank.mT,
                residual,
                cu_seqlens_m=cu,
                out={"D": values},
                tuned=False,
            )
        elif scales is None:
            act = gated_activation(operand, activation=activation)
            scatter_down(act, cu, bank, None, values, residual, bias=bias)
            del act
        else:
            scatter_packed_down(
                (operand, scales, outer), cu, bank, None, values, residual, bias
            )
        _gather_and_dot[(source.numel(),)](
            route.pointers,
            route.weight_pointers,
            route.route_pointers,
            source,
            values,
            dy,
            plan.hidden,
            plan.topk,
            ordered,
            next_power_of_2(plan.hidden),
        )
    route.synchronize()
    ds = (
        route.route_buffer.view(torch.float32)[: scores.numel()].view_as(scores).clone()
    )
    return dy, ds


# Optional LoRA inputs and bias, followed by the W2 operand and its scales.
type _DownReplay = tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor | None,
    Tensor | None,
]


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
    ordered: bool
    activation: str
    load_bank: Callable[[], NativePeerWeight | Tensor] | None
    plan: NativePeerPlan


class _PeerDown(Function):
    @staticmethod
    def forward(
        ctx: _PeerDownCtx,
        act: Tensor,
        residual: Tensor | None,
        scores: Tensor,
        source: Tensor,
        slots: Tensor,
        cu: Tensor,
        bank: PeerBank,
        plan: NativePeerPlan,
        packed: PackedDown | None,
        bias: Tensor | None,
        ordered: bool,
        activation: str,
        replay: tuple[Tensor | None, ...],
    ) -> Tensor:
        table, owner = plan.slots.buffers()
        if isinstance(bank, NativePeerWeight):
            packed = scatter_down(
                act, cu, bank, slots, table, residual, packed=packed, bias=bias
            )
            ctx.load_bank = bank.for_backward()
        else:
            scatter_bf16(
                act,
                cu,
                _values(bank),
                slots,
                table,
                residual,
                bias.detach() if bias is not None else None,
            )
            # FSDP may reshard after forward. Keep only the decoder for a
            # frozen packed weight and use saved-tensor hooks for dense banks.
            ctx.load_bank = None if isinstance(bank, Tensor) else bank.dequantize
        if replay:
            # MXFP8 reconstruction changes FP4 rounding decisions. Keep the exact
            # original packed W2 input in that case so dScores still matches.
            reduced, down_b, lora_cu, mixed = replay
            operand = (
                packed
                if plan.save_preactivation == DType.MXFP8 and packed is not None
                else (mixed, None, None)
            )
            replay = reduced, down_b, lora_cu, bias, *operand
        elif (
            residual is None
            and isinstance(bank, NativePeerWeight)
            and plan.save_preactivation is not None
            and plan.replay_down
        ):
            # A frozen expert needs only the original packed input for dScores.
            # Empty owners have no packed operand but must join the same exchanges.
            replay = None, None, None, bias, *(packed or (act, None, None))
        plan.route.synchronize()
        y = act.new_empty((plan.tokens, plan.hidden))
        # Even a frozen router can propagate score gradients to earlier adapters.
        # Either keep each unweighted output or regenerate it from the gate/up save.
        saved = (
            y.new_empty((scores.numel(), plan.hidden))
            if ctx.needs_input_grad[2] and not replay
            else None
        )
        ctx.ordered = ordered
        if ordered:
            from .expert_mix import _mix_forward

            _mix_forward[(plan.tokens,)](
                owner,
                scores,
                None,
                y,
                plan.hidden,
                plan.topk,
                next_power_of_2(plan.hidden),
                SNAPSHOT=saved,
                enable_fp_fusion=False,
            )
        else:
            _consume_slots(plan, y, scores, saved)
        saved_weight = bank if isinstance(bank, Tensor) else None
        ctx.save_for_backward(
            scores,
            source,
            cu,
            saved,
            plan.reload.down if plan.reload is not None else saved_weight,
            act if ctx.needs_input_grad[6] else None,
            *replay,
        )
        ctx.activation = activation
        ctx.plan = plan
        return y

    @staticmethod
    def backward(ctx: _PeerDownCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        tensors = ctx.saved_tensors
        scores, source, cu, saved, weight, rows = tensors[:6]
        replay = tensors[6:]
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
            rounding = (
                None
                if isinstance(bank, Tensor)
                else plan.reserve_activation_grad(source.numel() * plan.hidden)
            )
            if replay:
                dy, ds = _replay_down_grad(
                    plan,
                    grad,
                    scores,
                    source,
                    cu,
                    bank,
                    ctx.ordered,
                    ctx.activation,
                    *cast(_DownReplay, replay),
                )
            else:
                plan.route.stage(grad, scores)
                ds = None
                if saved is not None:
                    ds = torch.empty_like(scores)
                    _dots[(scores.numel(),)](
                        grad,
                        saved,
                        ds,
                        plan.hidden,
                        plan.topk,
                        next_power_of_2(plan.hidden),
                        ctx.ordered,
                    )
                if isinstance(bank, NativePeerWeight):
                    from .mxfp8_peer_gather import gather_down_grad

                    da, dy = gather_down_grad(
                        source,
                        cu,
                        bank,
                        plan.route,
                        plan.topk,
                        rounding=rounding,
                        weight_rng=plan.rounding_rng,
                    )
                    return (da, dy if residual_grad else None, ds) + (None,) * 10
                dy = grad.new_empty((source.numel(), plan.hidden))
                tile = min(8192, next_power_of_2(plan.hidden))
                _pull_weighted_dy[(source.numel(), triton.cdiv(plan.hidden, tile))](
                    plan.route.pointers,
                    plan.route.weight_pointers,
                    source,
                    dy,
                    plan.hidden,
                    plan.topk,
                    tile,
                )
            if isinstance(bank, Tensor):
                da = (
                    F.grouped_mm(dy, bank, offs=cu[1:])
                    if dy.size(0)
                    else dy.new_empty((0, bank.size(-1)))
                )
                dw, db = weight_grads(dy, rows, cu, ctx.needs_input_grad[9])
                return (
                    da,
                    dy if residual_grad else None,
                    ds,
                    None,
                    None,
                    None,
                    dw,
                    None,
                    None,
                    db,
                    None,
                    None,
                    None,
                )
            da = _project(
                dy,
                cu,
                bank.materialize_adjoint(rounding_rng=plan.rounding_rng),
                rounding=rounding,
            )
            return (da, dy if residual_grad else None, ds) + (None,) * 10


def native_peer_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: PeerBank,
    down: PeerBank,
    *,
    lora: tuple[Tensor, ...] | None = None,
    plan: NativePeerPlan,
    placement: Placement,
    adapter_slots: Tensor | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    ordered_bf16_sum: bool = False,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
) -> Tensor:
    """Run one routed layer. All ranks participate in each forward and backward."""
    if plan.slots.owner is None:
        raise RuntimeError("the native peer plan has been closed")
    native = isinstance(gate_up, NativePeerWeight)
    if native or isinstance(down, NativePeerWeight):
        if type(gate_up) is not type(down):
            raise ValueError("native block-scaled routing requires matching banks")
    elif any(
        isinstance(w, Tensor) and w.dtype != torch.bfloat16 for w in (gate_up, down)
    ):
        raise ValueError("dense peer experts require BF16 weights")
    if plan.compute is not None:
        arithmetic = (
            gate_up.weight_format
            if isinstance(gate_up, NativePeerWeight)
            else DType.BF16
        )
        if plan.compute == DType.FP8_BLOCK:
            if arithmetic not in (DType.BF16, DType.MXFP8):
                raise ValueError(
                    "128x128 FP8 requires BF16 decode or exact MXFP8 operands"
                )
        elif arithmetic != plan.compute:
            raise ValueError(
                f"peer plan expects {plan.compute} arithmetic, received {arithmetic} operands"
            )
    recompute = native and plan.save_preactivation is not None and lora is not None
    if recompute and plan.save_preactivation not in (DType.BF16, DType.MXFP8):
        raise ValueError("activation replay requires BF16 or MXFP8 saves")
    e, h = 2 * plan.experts_per_rank, plan.hidden
    i = down.shape[-1]
    for bias, width in ((gate_up_bias, 2 * i), (down_bias, h)):
        if bias is not None and (
            bias.shape != (e, width)
            or bias.device != x.device
            or (native and bias.requires_grad)
            or bias.dtype != x.dtype
            or not bias.is_contiguous()
        ):
            raise ValueError(
                "expected BF16 [experts, output] biases, frozen for native block-scaled banks"
            )
    # The workspace covers the largest configured rank. Inactive adapters
    # can leave a smaller rank, or no adapter at all, in a particular batch.
    r = lora[0].size(-2) if lora and lora[0].ndim >= 2 else 0
    pad = plan.rank - r
    shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
    num_adapters = 1
    if adapter_slots is not None:
        assert lora is not None
        num_adapters = lora[0].shape[0]
        shapes = tuple((num_adapters, *shape) for shape in shapes)
    if (
        x.shape != (plan.tokens, h)
        or ids.shape != (plan.tokens, plan.topk)
        or scores.shape != ids.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or scores.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or down.shape != (e, h, i)
        or gate_up.shape != (e, 2 * i, h)
        or i % 32
        or (
            lora is not None
            and (
                not 1 <= r <= plan.rank
                or len(lora) != len(shapes)
                or any(
                    v.shape != s or not v.is_floating_point()
                    for v, s in zip(lora, shapes)
                )
            )
        )
        or any(
            v.device != plan.slots.owner.device
            for v in (x, ids, scores, gate_up, down, *(lora or ()))
        )
    ):
        raise ValueError(
            "peer inputs and shared-outer LoRA factors must match the prepared EP geometry"
        )
    # The shared A factors only need source tokens. Project them while the
    # main stream publishes routes and source rows.
    gate_op = _PeerGateUp if native else BF16GateUp
    # For narrow experts the exact W2 input is cheaper to keep than the
    # per-route outputs needed for the gradient through the router.
    replay_bf16 = (
        plan.replay_down
        and plan.save_preactivation is not None
        and (
            isinstance(down, ReloadableWeight)
            or (
                isinstance(down, Tensor)
                and (not down.requires_grad or plan.checkpoint_routes)
            )
        )
        and i < h
    )
    if lora is None:
        low = x.new_empty((plan.tokens, 0))
    else:
        plan.projection_stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(plan.projection_stream):
            for tensor in (x, lora[0], lora[2]):
                tensor.record_stream(plan.projection_stream)
            if adapter_slots is not None:
                adapter_slots.record_stream(plan.projection_stream)
            low = _project_source(x, lora, adapter_slots)
            # Match grouped routing's source GEMM shape and BF16 rounding.
            # The grouped B projections need aligned features on the wire.
            if pad:
                low = F.pad(low.reshape(-1, 2, r), (0, pad)).flatten(1)
    source, dest = peer_routes(placement, plan.route, ids)
    ends = placement.ends
    lora_cu = F.pad(ends, (1, 0))
    cu = (
        lora_cu
        if adapter_slots is None
        else F.pad(ends[num_adapters - 1 :: num_adapters], (1, 0))
    )
    slots = torch.empty_like(source, dtype=torch.int32)
    _return_slots[(triton.cdiv(source.numel(), 256),)](
        source, slots, source.numel(), plan.slots.stride, 256
    )
    gate_args = x, low, source, dest, slots, cu, gate_up, plan, gate_up_bias
    if lora is None:
        if native and plan.save_preactivation is not None:
            act, _ = _PeerGateUp.apply(*gate_args, MoEActivation(activation).value)
        else:
            pre, _ = gate_op.apply(*gate_args)
            if plan.save_preactivation is None:
                act = gated_activation(pre, activation=activation)
            else:
                from .recompute import checkpointed_activation

                act, _ = checkpointed_activation(
                    pre,
                    None,
                    None,
                    MoEActivation(activation).value,
                    plan.save_preactivation,
                )
        return _PeerDown.apply(
            act,
            None,
            scores.contiguous(),
            source,
            slots,
            cu,
            down,
            plan,
            None,
            down_bias,
            ordered_bf16_sum,
            MoEActivation(activation).value,
            (None, None, None, act) if replay_bf16 else (),
        )

    gate_b, up_b, down_a, down_b = (lora[idx] for idx in (1, 3, 4, 5))
    if pad:
        gate_b, up_b = F.pad(gate_b, (0, pad)), F.pad(up_b, (0, pad))
        down_a = F.pad(down_a, (0, 0, 0, pad))
        down_b = F.pad(down_b, (0, pad))
    if adapter_slots is not None:
        gate_b, up_b, down_a = (
            w.transpose(0, 1)
            .to(x.dtype, memory_format=torch.contiguous_format)
            .flatten(0, 1)
            for w in (gate_b, up_b, down_a)
        )
    else:
        down_b = down_b.to(x.dtype)

    def factor(rows: Tensor, weight: Tensor) -> Tensor:
        return _FactorProjection.apply(rows.contiguous(), weight.to(x.dtype), lora_cu)

    reduced = packed = mixed = None
    if recompute:
        from .peer_gate_activation import PeerGateActivation

        act, reduced, mixed = PeerGateActivation.apply(
            x,
            low,
            gate_b.to(x.dtype),
            up_b.to(x.dtype),
            source,
            dest,
            slots,
            cu,
            lora_cu,
            gate_up,
            plan,
            MoEActivation(activation).value,
            gate_up_bias,
            down_a.to(x.dtype),
        )
    else:
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = gate_op.apply(*gate_args)
            gate_r, up_r = shared.chunk(2, dim=-1)
            gate = factor(gate_r, gate_b)
            up = factor(up_r, up_b)
        with torch.profiler.record_function("Expert activation"):
            if isinstance(down, NativeNVFP4Weight):
                act, q, scales, outer = _GatedNVFP4.apply(
                    pre,
                    gate,
                    up,
                    MoEActivation(activation).value,
                    cu,
                    down.expert_scales,
                )
                packed = q, scales, outer
            elif plan.save_preactivation is not None:
                from .recompute import checkpointed_activation

                act, reduced = checkpointed_activation(
                    pre,
                    gate,
                    up,
                    MoEActivation(activation).value,
                    plan.save_preactivation,
                    down_a=down_a,
                    ends=lora_cu[1:],
                )
            else:
                act = gated_activation(pre, gate, up, activation=activation)
    with torch.profiler.record_function("Down projection"):
        if reduced is None:
            reduced = factor(act, down_a)
        if adapter_slots is None:
            residual = lora_linear(reduced, down_b)
        else:
            residual = shared_adapter_linear(reduced, down_b, lora_cu)
            if plan.replay_down:
                # A later layer may overwrite the FP32 graph staging buffer.
                down_b = down_b.detach().to(x.dtype)
        # Mixed LoRA uses grouped reductions with explicit span boundaries.
        if plan.capture is not None and adapter_slots is None:
            plan.capture.defer_shared_gradients(low, reduced, residual)
        replay = ()
        if replay_bf16:
            replay = (reduced, down_b, lora_cu, act)
        elif recompute and plan.replay_down:
            replay = (reduced, down_b, lora_cu, mixed)
        return _PeerDown.apply(
            act,
            residual,
            scores.contiguous(),
            source,
            slots,
            cu,
            down,
            plan,
            packed,
            down_bias,
            ordered_bf16_sum,
            MoEActivation(activation).value,
            replay,
        )
