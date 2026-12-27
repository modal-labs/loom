"""Prepare the peer workspace and route each MoE layer to its expert owners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from loom.layers.moe import _project_source
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..cute_mlp import routed_mlp
from ..lora import pad_shared, validate_factors
from ..routing.rows import ExpertOutputNorm, ExpertRoutes
from ..weights.blockscaled import NativePeerWeight
from ..weights.mxfp8_training import MXFP8TrainingWeight
from .nvlink import PeerPlan, peer_routes, prepare_peer_plan
from .pipeline import DEFAULT_GATE_CHUNK_ROWS
from .placement import Placement

if TYPE_CHECKING:
    from ..cute_mlp import ExpertWeight
    from .replicas import ExpertReload


@dataclass
class NativePeerPlan:
    _route: PeerPlan | None
    tokens: int
    topk: int
    hidden: int
    experts_per_rank: int
    rank: int
    projection_stream: torch.cuda.Stream
    compute: DType | None = None
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS
    save_preactivation: DType | None = None
    replay_down: bool = True
    checkpoint_routes: bool = False
    reload: ExpertReload | None = None

    @property
    def route(self) -> PeerPlan:
        if self._route is None:
            raise RuntimeError("the native peer plan has been closed")
        return self._route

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
        view._route = copy(route)
        return view

    def close(self) -> None:
        """Release peer memory collectively after all backwards and graph replays."""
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
    compute: DType | None = None,
) -> NativePeerPlan:
    """Allocate scratch for one NVLink fabric and a bounded incoming row count.

    Prepare the same maximum tokens per rank on every peer. Call for_tokens
    with the actual source count for each variable-length microbatch.
    Use the plan in the same order on all ranks. Independent concurrent streams
    need their own plans and EP process groups.
    """
    if min(tokens, topk, experts_per_rank, rank, hidden) < 1 or hidden % 32 or rank % 8:
        raise ValueError("expected positive dimensions, H % 32 == 0, rank % 8 == 0")
    capacity = tokens * topk
    if capacity >= 2**31:
        raise ValueError("incoming expert rows must fit signed int32 offsets")
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    # Dispatch and gradient returns share a symmetric buffer. Each expert
    # writes one row per route and up to two narrow adapter gradients.
    route = prepare_peer_plan(
        group,
        device,
        max_rows=capacity,
        max_width=hidden + 2 * rank,
        max_slots=capacity,
    )
    return NativePeerPlan(
        route,
        tokens,
        topk,
        hidden,
        experts_per_rank,
        rank,
        torch.cuda.Stream(device),
        compute=compute,
        # Avoid another NVLink exchange for small batches. At 512 MiB per
        # buffer, two saved route tensors already cost 40 GiB over 40 layers.
        # All ranks must decide from the same workspace capacity.
        checkpoint_routes=2 * tokens * topk * hidden >= (512 << 20),
    )


def _project_peer_lora(
    x: Tensor,
    lora: tuple[Tensor, ...],
    adapter_slots: Tensor | None,
    padding: int,
    stream: torch.cuda.Stream,
) -> Tensor:
    """Overlap the shared A projections with route publication on the main stream."""
    stream.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(stream):
        for tensor in (x, *lora[:-2:2]):
            tensor.record_stream(stream)
        if adapter_slots is not None:
            adapter_slots.record_stream(stream)
        return pad_shared(
            _project_source(x, lora, adapter_slots), padding, gated=len(lora) == 6
        )


def peer_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    lora: tuple[Tensor, ...] | None = None,
    plan: NativePeerPlan,
    placement: Placement,
    adapter_slots: Tensor | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    output_norm: ExpertOutputNorm | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
) -> Tensor:
    """Run one routed layer. All ranks participate in each forward and backward."""
    activation = MoEActivation(activation)
    if (
        x.shape != (plan.tokens, plan.hidden)
        or ids.shape != (plan.tokens, plan.topk)
        or scores.shape != ids.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or scores.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or not (x.device == ids.device == scores.device == gate_up.device)
    ):
        raise ValueError("peer inputs must match the prepared EP geometry")

    route = plan.route
    route.gate_chunk_rows = plan.gate_chunk_rows
    route.gather_stream = plan.projection_stream
    trainable_mx = isinstance(gate_up, MXFP8TrainingWeight)
    if trainable_mx != isinstance(down, MXFP8TrainingWeight):
        raise ValueError("trainable MXFP8 requires two MXFP8 training banks")
    if trainable_mx:
        if (
            max(placement.rows, x.size(0)) > route.max_rows
            or x.size(1) > route.max_width
        ):
            raise ValueError("invalid local geometry for peer routing")
    else:
        arithmetic = (
            gate_up.weight_format
            if isinstance(gate_up, NativePeerWeight)
            else DType.BF16
        )
        if plan.compute is not None and arithmetic != plan.compute:
            raise ValueError(
                f"peer plan expects {plan.compute} arithmetic, received {arithmetic} operands"
            )
        if (
            gate_up.shape[0] != 2 * plan.experts_per_rank
            or down.shape[-1] % 32
            or gate_up.device != route.route_buffer.device
        ):
            raise ValueError("expert banks must match the prepared EP geometry")

    low = adapter_ends = None
    if lora is None and adapter_slots is not None:
        raise ValueError("adapter slots require stacked LoRA factors")
    if lora is not None:
        # Inactive adapters may leave a smaller rank than the shared workspace.
        rank = validate_factors(
            lora,
            down.shape,
            x.device,
            gated=activation.gated,
            stacked=adapter_slots is not None,
        )
        if rank > plan.rank:
            raise ValueError("LoRA rank exceeds peer workspace capacity")
        padding = plan.rank - rank
        low = _project_peer_lora(
            x, lora, adapter_slots, padding, plan.projection_stream
        )

    source, dest = peer_routes(placement, route, ids)
    ends = placement.ends
    if adapter_slots is not None:
        assert lora is not None
        adapters = lora[0].size(0)
        adapter_ends, ends = ends, ends[adapters - 1 :: adapters]
    return routed_mlp(
        x,
        ends,
        gate_up,
        down,
        routes=ExpertRoutes(source, dest, scores.contiguous(), plan),
        lora=lora,
        shared_reduced=low,
        adapter_ends=adapter_ends,
        activation=activation,
        save_preactivation=plan.save_preactivation,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        output_norm=output_norm,
    )
