"""Routed gated experts on one GPU or an explicit expert-parallel process group."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.distributed as dist
from torch import Tensor

from ..flops import FlopBatch, FlopCount
from ..kernels.moe.routed_rows import CombineRows, DispatchRows
from ..numerics import DType
from .adapter_routing import expert_batch
from .linear import linear_flops, project_lora_a
from .mixed_lora import mixed_mlp, validate_mixed_lora
from .moe_config import MoEActivation

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank as ExpertWeight
    from ..kernels.moe.grouped_linear import DocumentFactors
    from ..kernels.moe.native_peer import NativePeerPlan
    from ..kernels.moe.replicas import ReplicaPool
    from ..kernels.rounding_rng import SeedGenerator
    from .adapter_routing import DocumentRoutes


def gated_moe_flops(
    batch: FlopBatch,
    *,
    width: int,
    intermediate: int,
    experts: int,
    top_k: int,
    input_grad: bool,
    router_width: int | None = None,
) -> FlopCount:
    """Top-k router, gated experts and optional shared-outer LoRA."""
    tokens = batch.tokens
    routes = tokens * top_k
    router = batch.gemm(
        tokens,
        router_width or width,
        experts,
        input_grad=input_grad,
        weight_grad=batch.train_base,
    )
    gate_up = batch.gemm(
        routes,
        width,
        2 * intermediate,
        input_grad=input_grad,
        weight_grad=batch.train_base,
    )
    rank = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
    if rank:
        # Gate and up share their A projections across experts. Their B
        # projections and both down factors run once per routed token.
        gate_up += batch.gemm(
            tokens, width, 2 * rank, input_grad=input_grad, weight_grad=True
        )
        gate_up += batch.gemm(
            routes, rank, 2 * intermediate, input_grad=True, weight_grad=True
        )
    down = linear_flops(
        batch,
        intermediate,
        width,
        rows=routes,
        rank=rank,
        input_grad=bool(gate_up.backward),
    )
    return router + gate_up + down


def _invert(permutation: Tensor) -> Tensor:
    inverse = torch.empty_like(permutation)
    inverse.scatter_(
        0, permutation, torch.arange(permutation.numel(), device=permutation.device)
    )
    return inverse


def _project_source(
    rows: Tensor,
    lora: tuple[Tensor, ...],
    adapter_slots: Tensor | None = None,
    documents: DocumentFactors | None = None,
) -> Tensor:
    gate_a, _, up_a, _, _, _ = lora
    with torch.profiler.record_function("loom.moe.source_lora_A"):
        if adapter_slots is not None:
            from .mixed_lora import project_by_adapter

            return project_by_adapter(
                rows,
                torch.cat((gate_a, up_a), dim=1),
                adapter_slots,
                documents=documents,
            )
        return project_lora_a(rows, torch.cat((gate_a, up_a)).to(rows.dtype))


@dataclass(frozen=True, slots=True, kw_only=True)
class MoEWorkspace:
    """Bounds for a peer workspace shared across layers on the same mesh.

    Set compute=None to infer the arithmetic from each layer's weight banks.
    """

    tokens_per_rank: int
    topk: int
    hidden: int
    experts_per_rank: int
    lora_rank: int = 0
    compute: DType | None = DType.BF16
    rounding_rng: SeedGenerator | None = None
    align_experts: bool = False


@dataclass(slots=True, kw_only=True)
class MoEPlan:
    """Execution policy and reusable scratch shared by successive layers."""

    group: dist.ProcessGroup | None
    activation: MoEActivation
    ordered_bf16_sum: bool
    save_preactivation: DType | None
    _local_mlp: Callable[..., Tensor] | None = None
    _backend: str = "cute"
    _mixed_mlp: Callable[..., Tensor] | None = None
    _kernel_options: dict[str, Any] = field(default_factory=dict)
    _peer: NativePeerPlan | None = None
    _replicas: ReplicaPool | None = None

    @property
    def backend(self) -> str:
        """Resolved local expert implementation."""
        return self._backend

    @property
    def uses_peer(self) -> bool:
        return self._peer is not None

    def close(self) -> None:
        """Release peer buffers collectively after all backwards and graph replays."""
        if self._peer is not None:
            self._peer.close()
        if self._replicas is not None:
            self._replicas.close()
        self._replicas = None
        self._peer = None
        self._local_mlp = None


def build_moe_plan(
    device: torch.device | str,
    *,
    group: dist.ProcessGroup | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    ordered_bf16_sum: bool = False,
    save_preactivation: DType | None = DType.MXFP8,
    backend: str = "auto",
    peer: MoEWorkspace | None = None,
    local_mlp: Callable[..., Tensor] | None = None,
    kernel_options: dict[str, Any] | None = None,
) -> MoEPlan:
    """Choose expert kernels and communication once, before forwarding any rows.

    For EP, pass both a process group and a peer workspace. Every peer must
    prepare the same capacity and use the plan in the same order. Independent
    concurrent forwards require separate workspaces. Local execution infers
    expert shapes from the current tensors.
    Built-in CUDA kernels save post-LoRA gate/up in MXFP8 by default. Choose
    BF16 for uncompressed replay or None for ordinary autograd.
    """
    device = torch.device(device)
    activation = MoEActivation(activation)
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if device.type != "cuda" or local_mlp is not None:
        save_preactivation = None
    if group is not None and group.size() == 1:
        group = None
    if backend not in ("auto", "torch", "cute"):
        raise ValueError("backend must be auto, torch or cute")
    if group is not None and peer is None:
        raise ValueError("expert parallelism requires a peer workspace")
    peer_plan = None
    replicas = None
    if peer is not None:
        if group is None or backend == "torch" or local_mlp is not None:
            raise ValueError("peer routing requires CuTe and an EP group")
        if (
            min(peer.tokens_per_rank, peer.hidden, peer.experts_per_rank, peer.topk)
            <= 0
            or peer.lora_rank < 0
        ):
            raise ValueError(
                "peer dimensions must be positive and LoRA rank nonnegative"
            )
        from ..hardware import require_peer_access, require_training_gpu
        from ..kernels.moe.native_peer import prepare_native_peer_moe
        from ..kernels.moe.replicas import ReplicaPool

        if peer.compute not in (
            None,
            DType.BF16,
            DType.MXFP8,
            DType.MXFP4,
            DType.NVFP4,
            DType.FP8_BLOCK,
        ):
            raise ValueError("unsupported expert peer precision")
        if kernel_options and peer.compute in (None, DType.MXFP4, DType.NVFP4):
            raise ValueError("Mixed and FP4 peer routing own their kernel schedules")
        family = require_training_gpu(device)
        require_peer_access(group.size())
        peer_plan = prepare_native_peer_moe(
            group,
            device,
            tokens=peer.tokens_per_rank,
            topk=peer.topk,
            hidden=peer.hidden,
            experts_per_rank=peer.experts_per_rank,
            rank=max(8, peer.lora_rank + (-peer.lora_rank % 8)),
            # The generic fallback for trainable MXFP8 and custom kernels
            # can stage a full hidden row on every incoming route.
            compact=not kernel_options and peer.compute not in (None, DType.MXFP8),
            compute=DType.BF16 if family == "hopper" else peer.compute,
            stochastic_rounding=peer.rounding_rng is not None,
            rounding_rng=peer.rounding_rng,
            align_experts=peer.align_experts,
        )
        replicas = ReplicaPool(group, rounding_rng=peer_plan.rounding_rng)
        backend = "cute"

    if backend == "auto":
        sm100 = (
            device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10
        )
        backend = "cute" if sm100 and find_spec("quack") is not None else "torch"
    use_mixed_mlp = local_mlp is None
    if local_mlp is None:
        if backend == "torch":
            from ..kernels.moe.torch_mlp import torch_mlp as local_mlp

            if kernel_options:
                raise ValueError("a CuTe kernel schedule requires the cute backend")
        else:
            from ..kernels.moe.cute_mlp import routed_mlp as local_mlp
    return MoEPlan(
        group=group,
        activation=activation,
        ordered_bf16_sum=ordered_bf16_sum,
        save_preactivation=save_preactivation,
        _local_mlp=local_mlp,
        _backend=backend,
        _mixed_mlp=mixed_mlp if use_mixed_mlp else None,
        _peer=peer_plan,
        _replicas=replicas,
        _kernel_options=dict(kernel_options or {}),
    )


def run_moe(
    plan: MoEPlan,
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    lora: tuple[Tensor, ...] | None = None,
    adapter_slots: Tensor | None = None,
    rounding_rng: SeedGenerator | None = None,
    routes: DocumentRoutes | None = None,
    events: dict[str, torch.cuda.Event] | None = None,
) -> Tensor:
    """Apply a prepared gated MoE to [tokens, hidden] rows and [tokens, k] routes.

    Weights use interleaved gate/up [E,2I,H] and down [E,H,I]. Each EP rank
    owns a contiguous checkpoint interval. MoonEP-style balancing moves
    execution and reduces guest gradients to those owners. Gate/up A and down B
    are shared across experts. For mixed LoRA, stack all six factors on their
    leading adapter axis and pass a nondecreasing slot ID per source token.
    Pass rounding_rng to isolate this call's stochastic activation gradients
    and dynamic NVFP4 adjoints from other calls using the same plan or weights.
    """
    local_mlp = plan._local_mlp
    if local_mlp is None:
        raise RuntimeError("MoE plan is closed")
    if (
        expert_ids.ndim != 2
        or expert_ids.shape != scores.shape
        or expert_ids.shape[0] != states.shape[0]
    ):
        raise ValueError(
            "expected expert IDs and route scores of shape [source tokens, top_k]"
        )
    if plan.ordered_bf16_sum and states.dtype != torch.bfloat16:
        raise ValueError("ordered BF16 accumulation requires BF16 states")
    if adapter_slots is None and lora and lora[0].ndim == 3:
        raise ValueError("stacked LoRA factors require one adapter slot per token")
    if plan.group is not None and torch.is_grad_enabled() and not states.requires_grad:
        # A frozen source may still serve a remote owner. Every participant
        # must enter both collective adjoints.
        states = states.detach().requires_grad_()
    # Model.forward checks sorted slots once for the whole batch. Standalone
    # layer calls can pass hand-built banks and need their own validation.
    batch = expert_batch(plan.group)
    if adapter_slots is not None and batch is None:
        validate_mixed_lora(states, gate_up, down, lora, adapter_slots)
    if events is not None:
        events["start"] = torch.cuda.Event(enable_timing=True)
        events["start"].record()
    if (
        rounding_rng is None
        and batch is not None
        and batch.replay is not None
        and torch.is_grad_enabled()
    ):
        # Shared graph replay captures the original generator's device address.
        if events is not None:
            raise ValueError("MoE replay requires layer profiling to be disabled")
        output = batch.replay.run(
            plan,
            states,
            expert_ids,
            scores,
            adapter_slots,
            batch,
            gate_up,
            down,
            gate_up_bias,
            down_bias,
            lora,
            routes,
        )
        if output is not None:
            return output
    documents = routes.factors if routes is not None else None
    # Frozen experts also group the CP shards of a document together to
    # share the stochastic weight transpose. They have no adapter GEMMs.
    placement_slots = adapter_slots
    if lora is None:
        adapter_slots = None
    route_keys = routed_keys = None
    if routes is not None and routes.rng is not None:
        from ..kernels.moe.placement import row_bound
        from ..kernels.moe.route_keys import source_route_keys

        assert routes.seeds is not None
        route_keys = source_route_keys(expert_ids, routes.seeds)
        rows = expert_ids.numel()
        if plan._peer is not None:
            assert batch is not None
            rows = row_bound(
                batch.max_tokens * expert_ids.size(1),
                plan._peer.experts_per_rank,
                128 if plan._peer.align_experts else 1,
            )
        routed_keys = route_keys.new_empty(rows, 2)
        # Stable sorting creates at most one run of a document's rows per
        # source and expert. Leave room for a rotated prefix and padding.
        rounding_rng = routes.rng.for_routes(
            routed_keys, max_runs_per_expert=routes.capacity + 2
        )
    if rounding_rng is not None:
        from ..kernels.moe.torch_mlp import is_native_weight

        # Bind the owner before replication so guests receive its Philox state.
        if is_native_weight(gate_up):
            gate_up = gate_up.with_rounding_rng(rounding_rng)
        if is_native_weight(down):
            down = down.with_rounding_rng(rounding_rng)
    if plan.group is not None:
        from ..kernels.moe.mxfp8_training import MXFP8TrainingWeight
        from ..kernels.moe.native_peer import PeerBank, native_peer_moe
        from ..kernels.moe.placement import place_routes
        from ..kernels.moe.replicas import ExpertReload, replicate_experts

        peer, pool = plan._peer, plan._replicas
        assert peer is not None and pool is not None
        view = peer.for_tokens(states.size(0))
        if rounding_rng is not None:
            view.rounding_rng = rounding_rng
            view.stochastic_rounding = True
        view.save_preactivation = (
            plan.save_preactivation if torch.is_grad_enabled() else None
        )
        max_routes = (
            batch.max_tokens * expert_ids.size(1)
            if batch is not None
            else peer.route.max_slots
        )
        adapters = 1
        if routes is not None:
            adapters = routes.capacity
        elif adapter_slots is not None:
            assert lora is not None
            adapters = lora[0].size(0)
        capture = peer.capture
        placement = place_routes(
            expert_ids,
            gate_up.shape[0] * plan.group.size(),
            plan.group,
            max_routes,
            adapters=adapters,
            owner_gradients=documents is not None and torch.is_grad_enabled(),
            adapter_slots=placement_slots,
            alignment=128 if peer.align_experts else 1,
            live_tokens=capture.live_tokens if capture is not None else None,
            max_tokens=capture.max_tokens if capture is not None else None,
        )
        if routes is not None and documents is None:
            placement = replace(
                placement, ends=placement.ends[adapters - 1 :: adapters].contiguous()
            )
        if documents is not None and torch.is_grad_enabled():
            from ..kernels.moe.owner_gradients import OwnerGradients

            documents = replace(
                documents,
                owner=OwnerGradients.prepare(
                    placement,
                    pool,
                    max_rows=peer.route.route_buffer.numel(),
                    max_width=max(peer.hidden, down.shape[-1]) + peer.rank,
                ),
            )
        if not plan._kernel_options:
            view.reload = ExpertReload.for_trainable(
                pool, placement.replicas, gate_up, down
            )
        gate_up, down, gate_up_bias, down_bias, lora = replicate_experts(
            placement.replicas,
            pool,
            gate_up,
            down,
            gate_up_bias,
            down_bias,
            lora,
            reload=view.reload,
        )
        # Trainable MXFP8 uses independent vertical casts for the FP32 dW GEMM.
        if isinstance(gate_up, MXFP8TrainingWeight) != isinstance(
            down, MXFP8TrainingWeight
        ):
            raise ValueError("trainable MXFP8 requires two MXFP8 training banks")
        if (
            not plan._kernel_options
            and isinstance(gate_up, PeerBank)
            and isinstance(down, PeerBank)
        ):
            return native_peer_moe(
                states,
                expert_ids,
                scores.float(),
                gate_up,
                down,
                plan=view,
                placement=placement,
                documents=documents,
                route_keys=route_keys,
                routed_keys=routed_keys,
                activation=plan.activation,
                ordered_bf16_sum=plan.ordered_bf16_sum,
                lora=lora,
                adapter_slots=adapter_slots,
                gate_up_bias=gate_up_bias,
                down_bias=down_bias,
                events=events,
            )
    options = {**plan._kernel_options, "activation": plan.activation}
    if plan.save_preactivation is not None and torch.is_grad_enabled():
        options["save_preactivation"] = plan.save_preactivation
    if adapter_slots is not None and plan._mixed_mlp is not None:
        options["backend"] = plan._backend
        local_mlp = plan._mixed_mlp
    if documents is not None:
        options["documents"] = documents
    if gate_up_bias is not None:
        options["gate_up_bias"] = gate_up_bias
    if down_bias is not None:
        options["down_bias"] = down_bias
    if plan.group is not None:
        from ..kernels.moe.nvlink import peer_moe

        view.route.gate_chunk_rows = view.gate_chunk_rows
        view.route.gather_stream = view.projection_stream
        return peer_moe(
            states,
            expert_ids,
            scores.float(),
            gate_up,
            down,
            plan=view.route,
            placement=placement,
            documents=documents,
            route_keys=route_keys,
            routed_keys=routed_keys,
            lora=lora,
            local_mlp=local_mlp,
            options=options,
            ordered_bf16_sum=plan.ordered_bf16_sum,
            adapter_slots=adapter_slots,
        )
    return _grouped_routes(
        states,
        expert_ids,
        scores,
        gate_up,
        down,
        plan=plan,
        lora=lora,
        adapter_slots=adapter_slots,
        local_mlp=local_mlp,
        documents=documents,
        route_keys=route_keys,
        routed_keys=routed_keys,
        options=options,
        events=events,
    )


def _grouped_routes(
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    plan: MoEPlan,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor | None,
    local_mlp: Callable[..., Tensor],
    options: dict[str, Any],
    documents: DocumentFactors | None,
    route_keys: Tensor | None,
    routed_keys: Tensor | None,
    events: dict[str, torch.cuda.Event] | None,
) -> Tensor:
    """Group local rows by expert and adapter, then restore token order."""

    def mark(name: str) -> None:
        if events is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[name] = event

    adapters = lora[0].size(0) if adapter_slots is not None and lora else 1
    if documents is not None:
        adapters = documents.slots.numel()
    top_k = expert_ids.size(1)
    keys = (
        expert_ids
        if adapter_slots is None
        else expert_ids.long() * adapters + adapter_slots[:, None]
    )
    values, order = keys.flatten().sort(stable=True)
    if route_keys is not None:
        assert routed_keys is not None
        torch.index_select(route_keys, 0, order, out=routed_keys)
    boundaries = torch.arange(
        1, gate_up.shape[0] * adapters + 1, device=expert_ids.device
    )
    ends = torch.searchsorted(values, boundaries).int()
    slot_inverse = _invert(order)
    if adapter_slots is not None:
        options["adapter_ends"] = ends
    expert_ends = ends[adapters - 1 :: adapters].contiguous()

    def dispatch(rows: Tensor) -> Tensor:
        return DispatchRows.apply(rows, order // top_k, slot_inverse, top_k)

    def combine(returned: Tensor) -> Tensor:
        if plan.ordered_bf16_sum:
            from ..kernels.moe.expert_mix import ordered_sum

            return ordered_sum(returned, scores, order, slot_inverse)
        return CombineRows.apply(returned, order, slot_inverse, scores)

    reduced = None
    if lora is not None:
        mark("A_start")
        reduced = _project_source(states, lora, adapter_slots, documents)
        mark("A_end")
    fuse_local = False
    if plan._backend == "cute":
        from ..kernels.moe.cute_mlp import routed_mlp

        # Let the local kernel gather source rows inside the gate GEMM.
        if local_mlp is routed_mlp:
            options["local_routes"] = order, slot_inverse, top_k
            # The router gradient needs the unweighted expert outputs. For narrow
            # frozen experts keep W2's input instead, just like the peer path.
            if (
                "save_preactivation" in options
                and states.size(0)
                and scores.requires_grad
                and lora is not None
                and isinstance(down, Tensor)
                and not down.requires_grad
                and "down_bias" not in options
                and down.size(-1) < down.size(-2)
            ):
                options["combine"] = combine
            fuse_local = True
    mark("dispatch_start")
    with torch.profiler.record_function("loom.moe.dispatch"):
        local_x = states if fuse_local else dispatch(states)
        local_a = dispatch(reduced) if reduced is not None else None
    mark("dispatch_end")
    local_y = local_mlp(
        local_x,
        expert_ends,
        gate_up,
        down,
        lora=lora,
        shared_reduced=local_a,
        **options,
    )
    if "combine" in options:
        return local_y
    return combine(local_y)


def reduce_shared_lora_grads(
    lora: tuple[Tensor, ...], group: dist.ProcessGroup | None = None
) -> None:
    """Sum the contributions to replicated source A and down B after accumulation."""
    if group is None:
        return
    for factor in (lora[0], lora[2], lora[5]):
        if factor.grad is not None:
            grad = factor.grad
            wire = grad.contiguous()
            dist.all_reduce(wire, group=group)
            if wire is not grad:
                grad.copy_(wire)
