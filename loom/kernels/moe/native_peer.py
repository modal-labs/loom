"""Pipelined expert projections with direct NVLink reads and return stores."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...layers.adapter_routing import ExpertGraphBuffers
from ...layers.moe import _project_source
from ...layers.moe_config import MoEActivation
from ...numerics import DType
from ..autograd import Function, FunctionCtx
from ..rounding_rng import RoundingReservation, SeedGenerator
from ..triton_utils import next_power_of_2
from .activation import _GatedNVFP4, gated_activation
from .bf16_peer import BF16GateUp, weight_grads
from .blockscaled import (
    NativeMXFP4Weight,
    NativeMXFP8Weight,
    NativeNVFP4Weight,
    NativePeerWeight,
    _project,
)
from .cute_mlp import _FactorProjection, _values
from .fp8_block import FP8BlockWeight
from .inkling_quant import InklingPackedWeight
from .nvfp4_peer_gather import (
    gather_gate_up,
    publish_mxfp4_rows,
    publish_mxfp8_rows,
    publish_nvfp4_rows,
)
from .nvfp4_peer_scatter import PackedDown, scatter_down, scatter_packed_down
from .nvlink import (
    PeerPlan,
    _dots,
    _grid,
    _pull,
    _pull_sum,
    _pull_weighted_dy,
    peer_routes,
    prepare_peer_plan,
)
from .peer_pipeline import DEFAULT_GATE_CHUNK_ROWS
from .peer_slots import PeerSlots
from .placement import Placement, row_bound
from .scatter_gemm import scatter_bf16
from .torch_mlp import ReloadableWeight

PeerBank = (
    Tensor | ReloadableWeight | InklingPackedWeight | FP8BlockWeight | NativePeerWeight
)


@dataclass
class NativePeerPlan:
    _route: PeerPlan | None
    slots: PeerSlots
    tokens: int
    topk: int
    hidden: int
    experts_per_rank: int
    rank: int
    projection_stream: torch.cuda.Stream
    rounding_rng: SeedGenerator
    compute: DType | None = None
    stochastic_rounding: bool = True
    cache_tiles: bool | None = None
    use_tma_gather: bool = False
    gate_up_backend: Literal["peer", "staged"] = "staged"
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS
    scatter_dx: bool = True
    gather_dy: bool = True
    push_dy: bool = False
    fuse_activation_cast: bool = True
    align_experts: bool = False
    fuse_gate_grad_cast: bool = False
    save_preactivation: DType | None = None
    replay_down: bool = True
    _owns_workspace: bool = True
    graph: ExpertGraphBuffers | None = None

    @property
    def route(self) -> PeerPlan:
        if self._route is None or self.slots.owner is None:
            raise RuntimeError("the native peer plan has been closed")
        return self._route

    def for_tokens(
        self, tokens: int, *, graph: ExpertGraphBuffers | None = None
    ) -> NativePeerPlan:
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
        view.graph = graph
        view._owns_workspace = False
        view._route = copy(route)
        return view

    def reserve_activation_grad(self, num_values: int) -> RoundingReservation | None:
        """Allocate draws in backward so forward checkpoint recomputation is RNG-free."""
        if not self.stochastic_rounding:
            return None
        if self.graph is None:
            return self.rounding_rng.reserve_rounding(num_values)
        # Every executor gets exactly topk routes per live source token.
        # The remaining rows receive zero upstream gradient and are discarded.
        return self.rounding_rng.reserve_rounding_prefix(
            num_values, self.tokens, self.graph.live_tokens
        )

    def close(self) -> None:
        """Release peer memory collectively after all backwards and graph replays."""
        if self._owns_workspace:
            self.slots.close()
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
    compact: bool = False,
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
    Compact staging requires scattered dX and pulled dY.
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
    # Forward publishes one [x, gate-A, up-A] per source token. The wide
    # return rows go straight to PeerSlots. Only the two narrow LoRA
    # gradients can require a symmetric row for every incoming route.
    width = hidden + 2 * rank
    staging = (
        max(tokens, triton.cdiv(capacity * 2 * rank, width)) if compact else capacity
    )
    route = prepare_peer_plan(
        group,
        device,
        max_rows=staging,
        max_routes=capacity,
        max_width=width,
        max_slots=tokens * topk,
        gate_chunk_rows=None,
    )
    # The GEMM uses its activation row count for the local view of the VMM
    # tensor. Padded experts can exceed the number of physical route slots.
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
    )


def _dispatch_gate_up(
    x: Tensor,
    low: Tensor,
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    plan: NativePeerPlan,
    events: dict[str, torch.cuda.Event] | None,
    bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    route = plan.route
    route.synchronize()
    peer_slots = plan.slots if plan.use_tma_gather else None
    if isinstance(bank, NativeMXFP4Weight):
        publish_mxfp4_rows(x.contiguous(), route)
    elif isinstance(bank, NativeMXFP8Weight):
        publish_mxfp8_rows(x.contiguous(), route)
    else:
        publish_nvfp4_rows(x.contiguous(), route, peer_slots=peer_slots)
    if low.size(1):
        main = torch.cuda.current_stream(x.device)
        main.wait_stream(plan.projection_stream)
        low.record_stream(main)
    offset = route.max_rows * plan.hidden
    route.buffers[0][0][offset : offset + low.numel()].copy_(low.reshape(-1))
    route.synchronize()
    if events is not None:
        events["gate_up_start"] = torch.cuda.Event(enable_timing=True)
        events["gate_up_start"].record()
    local_low = low.new_empty((source.numel(), low.size(1)))
    if plan.gate_up_backend == "staged":
        from .peer_gate import gather_gate_up as staged_gate_up

        pre = staged_gate_up(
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
    else:
        assert isinstance(bank, NativeNVFP4Weight)
        pre = gather_gate_up(
            source,
            cu,
            bank,
            route,
            plan.topk,
            cache_tiles=plan.cache_tiles,
            peer_slots=peer_slots,
        )
        if low.size(1):
            tile = min(2048, next_power_of_2(low.size(1)))
            _pull[(source.numel(), triton.cdiv(low.size(1), tile))](
                route.pointers + offset * x.element_size(),
                source,
                local_low,
                low.size(1),
                plan.topk,
                tile,
            )
    if events is not None:
        events["gate_up_end"] = torch.cuda.Event(enable_timing=True)
        events["gate_up_end"].record()
    return pre, local_low


def _return_gate_grad(
    grad: Tensor,
    scales: Tensor | None,
    dlow: Tensor,
    cu: Tensor,
    dest: Tensor,
    slots: Tensor | None,
    bank: NativePeerWeight | Tensor,
    plan: NativePeerPlan,
) -> tuple[Tensor, Tensor]:
    route = plan.route
    rounding = (
        plan.reserve_activation_grad(grad.numel())
        if scales is None and not isinstance(bank, Tensor)
        else None
    )
    if plan.scatter_dx:
        from .mxfp8_peer_scatter import scatter_input_grad

        assert slots is not None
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
        low_pointers = route.pointers
    else:
        assert not isinstance(bank, Tensor)
        wide = _project(
            grad,
            cu,
            bank.materialize_adjoint(rounding_rng=plan.rounding_rng),
            rounding=rounding,
        )
        route.stage(wide, extra=dlow.contiguous())
        dx = _sum_peer_rows(route.pointers, dest, plan.hidden, plan)
        low_pointers = (
            route.pointers + wide.element_size() * route.max_rows * plan.hidden
        )
    if not dlow.size(1):
        return dx, dlow.new_empty((plan.tokens, 0))
    grad = _sum_peer_rows(low_pointers, dest, dlow.size(1), plan)
    if plan.graph is not None:
        plan.graph.gate_up_grad[: plan.tokens].copy_(grad)
    return dx, grad


class _PeerGateUpCtx(
    FunctionCtx[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]
):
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
        events: dict[str, torch.cuda.Event] | None,
        bias: Tensor | None,
        activation: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        pre, local_low = _dispatch_gate_up(x, low, source, cu, bank, plan, events, bias)
        ctx.activation = activation
        saved = scales = None
        if activation is not None:
            from .recompute import activate_and_save

            assert plan.save_preactivation is not None
            pre, saved, scales = activate_and_save(
                pre, None, None, activation, plan.save_preactivation
            )
        ctx.save_for_backward(
            cu, dest, slots if plan.scatter_dx else None, saved, scales
        )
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
                saved,
                None,
                None,
                dpre,
                cu,
                ctx.activation,
                None,
                rounding,
                saved_scales,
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
    Grad: tl.tensor,
    WeightPtrs: tl.tensor,
    ScoreGradPtrs: tl.tensor,
    Source: tl.tensor,
    Values: tl.tensor,
    Dy: tl.tensor,
    stride: tl.constexpr,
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
    token = peer * stride + slot // TOPK
    grad = tl.load(Grad + token * H + col, valid & (col < H), 0.0).to(tl.float32)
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
    route.synchronize()
    table, owner = plan.slots.buffers()
    owner[: plan.tokens].copy_(grad)
    route.buffers[1][0][: scores.numel()].copy_(scores.view(-1))
    route.synchronize()
    residual = None
    if down_b is not None:
        assert reduced is not None
        if plan.graph is not None:
            # _gather_and_dot overwrites the residual with its gradient.
            # Leave it in shared scratch for the exact-length LoRA reduction.
            rows = reduced.size(0)
            plan.graph.down_input[:rows].copy_(reduced)
            residual = torch.mm(reduced, down_b.T, out=plan.graph.down_grad[:rows])
        elif down_b.ndim == 2:
            residual = F.linear(reduced, down_b)
        elif torch.cuda.get_device_capability(grad.device)[0] != 10:
            assert lora_cu is not None
            residual = F.grouped_mm(reduced, down_b.mT, offs=lora_cu[1:])
        else:
            from ..quack import gemm

            residual = gemm(reduced, down_b.mT, cu_seqlens_m=lora_cu, tuned=False)
    dy = (
        residual
        if residual is not None
        else grad.new_empty((source.numel(), plan.hidden))
    )
    if source.numel():
        # Replay stays local. Size W2 output by the actual incoming rows
        # instead of reserving worst-case expert skew on every peer.
        values = grad.new_empty((source.numel(), plan.hidden))
        if isinstance(bank, Tensor):
            from ..quack import bf16_residual

            assert bias is None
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
            table,
            route.weight_pointers,
            route.route_pointers,
            source,
            values,
            dy,
            plan.slots.stride,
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
        Tensor | None,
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
        dest: Tensor,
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
        if plan.use_tma_gather:
            # The W13 gather and W2 scatter share these VMM mappings. All peers
            # must finish reading this rank's source tokens before we reuse them.
            plan.route.synchronize()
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
            and plan.save_preactivation == DType.MXFP8
            and plan.replay_down
            and not plan.push_dy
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
                None,
                None,
                y,
                plan.hidden,
                plan.topk,
                next_power_of_2(plan.hidden),
                False,
                saved,
                enable_fp_fusion=False,
            )
        else:
            _consume_slots(plan, y, scores, saved)
        ctx.save_for_backward(
            scores,
            source,
            dest if plan.push_dy else None,
            cu,
            saved,
            bank if isinstance(bank, Tensor) else None,
            act if ctx.needs_input_grad[7] else None,
            *replay,
        )
        ctx.activation = activation
        ctx.plan = plan
        return y

    @staticmethod
    def backward(ctx: _PeerDownCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        tensors = ctx.saved_tensors
        scores, source, dest, cu, saved, weight, rows = tensors[:7]
        replay = tensors[7:]
        with torch.profiler.record_function("Down projection backward"):
            plan = ctx.plan
            residual_grad = ctx.needs_input_grad[1]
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
            elif plan.push_dy:
                from .mxfp8_peer_gather import push_down_grad

                assert dest is not None and isinstance(bank, NativePeerWeight)
                da, dy, ds = push_down_grad(
                    grad,
                    scores,
                    saved,
                    source,
                    dest,
                    cu,
                    bank,
                    plan.route,
                    plan.topk,
                    rounding=rounding,
                    weight_rng=plan.rounding_rng,
                )
                return (da, dy if residual_grad else None, ds) + (None,) * 11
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
                if plan.gather_dy and isinstance(bank, NativePeerWeight):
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
                    return (da, dy if residual_grad else None, ds) + (None,) * 11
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
                dw, db = weight_grads(dy, rows, cu, ctx.needs_input_grad[10])
                return (
                    da,
                    dy if residual_grad else None,
                    ds,
                    None,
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
            return (da, dy if residual_grad else None, ds) + (None,) * 11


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
    events: dict[str, torch.cuda.Event] | None = None,
) -> Tensor:
    """Run one routed layer. All ranks participate in each forward and backward."""
    if plan.slots.owner is None:
        raise RuntimeError("the native peer plan has been closed")
    if plan.gate_up_backend not in ("peer", "staged"):
        raise ValueError("gate_up_backend must be 'peer' or 'staged'")
    if plan.use_tma_gather and plan.gate_up_backend != "peer":
        raise ValueError("TMA gather4 requires gate_up_backend='peer'")
    native = isinstance(gate_up, NativePeerWeight)
    nvfp4 = isinstance(down, NativeNVFP4Weight)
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
    if not native and (not plan.scatter_dx or plan.push_dy):
        raise ValueError("BF16 peer routing requires scattered dX and gathered dY")
    if (
        not plan.scatter_dx or plan.push_dy
    ) and plan.route.max_rows < plan.route.route_buffer.numel():
        raise ValueError("pushing dY or staging dX requires compact=False")
    recompute = native and plan.save_preactivation is not None and lora is not None
    if recompute and (
        not plan.scatter_dx or plan.save_preactivation not in (DType.BF16, DType.MXFP8)
    ):
        raise ValueError(
            "activation replay requires LoRA, dX scatter and BF16 or MXFP8 saves"
        )
    if (not nvfp4 or gate_up_bias is not None) and plan.gate_up_backend != "staged":
        raise ValueError("the single-kernel gather requires bias-free NVFP4")
    if (
        plan.fuse_gate_grad_cast
        and not recompute
        and (
            not nvfp4
            or gate_up_bias is not None
            or lora is None
            or not plan.scatter_dx
            or not plan.fuse_activation_cast
        )
    ):
        raise ValueError(
            "fused gate backward requires a bias-free NVFP4 projection with LoRA"
        )
    if ordered_bf16_sum and plan.push_dy:
        raise ValueError("ordered BF16 routing requires the gathered gradient schedule")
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
        if num_adapters == 1:
            lora = tuple(w[0] for w in lora)
            adapter_slots = None
        else:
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
            or (isinstance(down, Tensor) and not down.requires_grad)
        )
        and down_bias is None
        and i < h
    )
    use_cute = torch.cuda.get_device_capability(x.device)[0] == 10
    if lora is None:
        low = x.new_empty((plan.tokens, 0))
    else:
        plan.projection_stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(plan.projection_stream):
            for tensor in (x, lora[0], lora[2]):
                tensor.record_stream(plan.projection_stream)
            if adapter_slots is not None:
                adapter_slots.record_stream(plan.projection_stream)
            low = _project_source(x, lora, adapter_slots, use_cute=use_cute)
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
    if lora is None:
        args = x, low, source, dest, slots, cu, gate_up, plan, events, gate_up_bias
        if native and plan.scatter_dx and plan.save_preactivation is not None:
            act, _ = _PeerGateUp.apply(*args, MoEActivation(activation).value)
        else:
            pre, _ = gate_op.apply(*args)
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
            dest,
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
        # Repeating the small down-B bank keeps the much wider routed
        # activations in expert order all the way to the peer scatter.
        down_b = (
            down_b.expand(e, -1, -1, -1)
            .to(x.dtype, memory_format=torch.contiguous_format)
            .flatten(0, 1)
        )

    def factor(rows: Tensor, weight: Tensor) -> Tensor:
        if use_cute:
            return _FactorProjection.apply(
                rows.contiguous(), weight.to(x.dtype), lora_cu
            )
        from .grouped_linear import grouped_linear

        return grouped_linear(rows, weight, lora_cu[1:])

    reduced = None
    replay = ()
    down_b = down_b.to(x.dtype)
    if recompute or plan.fuse_gate_grad_cast:
        from .peer_gate_activation import PeerGateActivation

        outputs = PeerGateActivation.apply(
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
            down.expert_scales if isinstance(down, NativeNVFP4Weight) else None,
            plan,
            MoEActivation(activation).value,
            events,
            gate_up_bias,
            down_a.to(x.dtype) if recompute else None,
        )
        if recompute:
            act, reduced, mixed = outputs
            if plan.replay_down and not plan.push_dy:
                replay = (reduced, down_b, lora_cu, mixed)
            packed = None
        else:
            act, lora_act, q, scales, outer = outputs
            packed = q, scales, outer
    else:
        with torch.profiler.record_function("Gate/up projection"):
            pre, shared = gate_op.apply(
                x, low, source, dest, slots, cu, gate_up, plan, events, gate_up_bias
            )
            gate_r, up_r = shared.chunk(2, dim=-1)
            gate = factor(gate_r, gate_b)
            up = factor(up_r, up_b)
        with torch.profiler.record_function("Expert activation"):
            packed = None
            if plan.fuse_activation_cast and isinstance(down, NativeNVFP4Weight):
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
                    use_cute=use_cute,
                )
            else:
                act = gated_activation(pre, gate, up, activation=activation)
        lora_act = act
    with torch.profiler.record_function("Down projection"):
        if reduced is None:
            reduced = factor(lora_act, down_a)
        residual = (
            F.linear(reduced, down_b)
            if adapter_slots is None
            else factor(reduced, down_b)
        )
        if replay_bf16:
            replay = (reduced, down_b, lora_cu, act)
        if plan.graph is not None and not replay:
            # The saved-output path skips _replay_down_grad. Export the
            # same operands from the linear edge during backward capture.
            buffers = plan.graph

            def stage_down(grad: Tensor) -> None:
                buffers.down_input[: grad.size(0)].copy_(reduced)
                buffers.down_grad[: grad.size(0)].copy_(grad)

            residual.register_hook(stage_down)
        return _PeerDown.apply(
            act,
            residual,
            scores.contiguous(),
            source,
            dest,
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
