"""Routed experts on one GPU or an explicit expert-parallel process group."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from ..flops import FlopBatch, FlopCount
from ..kernels.moe.capture import current_capture
from ..kernels.moe.lora import source_weight
from ..kernels.moe.routing.rows import CombineRows, DispatchRows
from ..numerics import DType
from .adapter_routing import expert_batch
from .linear import linear_flops, project_lora_a
from .mixed_lora import mixed_mlp, project_by_adapter, validate_mixed_lora
from .moe_config import MoEActivation

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..kernels.moe.peer.native import NativePeerPlan
    from ..kernels.moe.peer.replicas import ReplicaPool

    # The two projections, their biases and any LoRA factors travel together.
    type _ExpertParams = tuple[
        ExpertBank, ExpertBank, Tensor | None, Tensor | None, tuple[Tensor, ...] | None
    ]


def gated_moe_flops(
    batch: FlopBatch,
    *,
    width: int,
    intermediate: int,
    experts: int,
    top_k: int,
    input_grad: bool,
    router_width: int | None = None,
    gated: bool = True,
) -> FlopCount:
    """Top-k router, experts and optional shared-outer LoRA."""
    tokens = batch.tokens
    routes = tokens * top_k
    router = linear_flops(batch, router_width or width, experts, input_grad=input_grad)
    projections = 2 if gated else 1
    gate_up = linear_flops(
        batch, width, projections * intermediate, rows=routes, input_grad=input_grad
    )
    rank = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
    if rank:
        # Gate and up share their A projections across experts. Their B
        # projections and both down factors run once per routed token.
        gate_up += batch.gemm(
            tokens, width, projections * rank, input_grad=input_grad, weight_grad=True
        )
        gate_up += batch.gemm(
            routes, rank, projections * intermediate, input_grad=True, weight_grad=True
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


def _project_source(
    rows: Tensor,
    lora: tuple[Tensor, ...],
    adapter_slots: Tensor | None = None,
) -> Tensor:
    with torch.profiler.record_function("loom.moe.source_lora_A"):
        weight = source_weight(lora)
        if adapter_slots is not None:
            return project_by_adapter(rows, weight, adapter_slots)
        low = project_lora_a(rows, weight.to(rows.dtype))
        if (capture := current_capture()) is not None:
            low.register_hook(capture.save_gate)
        return low


@dataclass(frozen=True, slots=True, kw_only=True)
class MoEWorkspace:
    """Bounds for a peer workspace shared across layers on the same mesh.

    Set compute=None to infer the arithmetic from each layer's weight banks.
    For MXFP8, specify whether the banks use MXFP8TrainingWeight or frozen
    packed weights to reduce scratch space. Leave unset to support both.
    """

    tokens_per_rank: int
    topk: int
    hidden: int
    experts_per_rank: int
    lora_rank: int = 0
    compute: DType | None = DType.BF16
    mxfp8_training: bool | None = None
    align_experts: bool = False

    def _prepare(
        self, device: torch.device, group: dist.ProcessGroup
    ) -> tuple[NativePeerPlan, ReplicaPool]:
        dims = self.tokens_per_rank, self.hidden, self.experts_per_rank, self.topk
        if min(dims) <= 0 or self.lora_rank < 0:
            raise ValueError(
                "peer dimensions must be positive and LoRA rank nonnegative"
            )
        if (
            self.compute not in (None, DType.BF16)
            and not DType(self.compute).is_block_scaled
        ):
            raise ValueError("unsupported expert peer precision")

        from ..hardware import require_peer_access, require_training_gpu
        from ..kernels.moe.peer.native import prepare_native_peer_moe
        from ..kernels.moe.peer.replicas import ReplicaPool

        family = require_training_gpu(device)
        require_peer_access(group.size())
        peer_plan = prepare_native_peer_moe(
            group,
            device,
            tokens=self.tokens_per_rank,
            topk=self.topk,
            hidden=self.hidden,
            experts_per_rank=self.experts_per_rank,
            rank=max(8, (self.lora_rank + 7) // 8 * 8),
            mxfp8_training=self.mxfp8_training,
            compute=DType.BF16 if family == "hopper" else self.compute,
            align_experts=self.align_experts,
        )
        return peer_plan, ReplicaPool(group)


@dataclass(slots=True, kw_only=True)
class MoEPlan:
    """Execution policy and reusable scratch shared by successive layers."""

    group: dist.ProcessGroup | None
    activation: MoEActivation
    ordered_bf16_sum: bool
    save_preactivation: DType | None
    _local_mlp: Callable[..., Tensor] | None = None
    _backend: str = "cute"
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


@dataclass(frozen=True, slots=True)
class PartialMix:
    """Mix experts as a tensor-parallel sampler does, one GPU's experts at a time.

    shared holds the BF16 shared-expert output of each sampler GPU, [gpus, tokens,
    hidden]. Every GPU owns an equal range of consecutive experts. It sums their
    weighted outputs in FP32 in route order, adds LoRA, applies scale and rounds
    to BF16. Then it adds its shared output and rounds again. The all-reduce adds
    the GPUs in rank order in FP32 and rounds once.
    """

    shared: Tensor
    scale: float


def build_moe_plan(
    device: torch.device | str,
    *,
    group: dist.ProcessGroup | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    ordered_bf16_sum: bool = False,
    save_preactivation: DType | None = DType.MXFP8,
    backend: str = "auto",
    peer: MoEWorkspace | None = None,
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
    if group is not None and group.size() == 1:
        group = None
    if backend not in ("auto", "torch", "cute"):
        raise ValueError("backend must be auto, torch or cute")
    if group is not None and peer is None:
        raise ValueError("expert parallelism requires a peer workspace")
    peer_plan = replicas = None
    if peer is not None:
        if group is None or backend == "torch":
            raise ValueError("peer routing requires CuTe and an EP group")
        peer_plan, replicas = peer._prepare(device, group)
        backend = "cute"
    elif backend == "auto":
        sm100 = (
            device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10
        )
        backend = "cute" if sm100 and find_spec("quack") is not None else "torch"
    if backend == "torch":
        from ..kernels.moe.torch_mlp import torch_mlp as local_mlp
    else:
        from ..kernels.moe.cute_mlp import routed_mlp as local_mlp
    return MoEPlan(
        group=group,
        activation=activation,
        ordered_bf16_sum=ordered_bf16_sum,
        save_preactivation=save_preactivation if device.type == "cuda" else None,
        _local_mlp=local_mlp,
        _backend=backend,
        _peer=peer_plan,
        _replicas=replicas,
    )


def run_moe(
    plan: MoEPlan,
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    lora: tuple[Tensor, ...] | None = None,
    adapter_slots: Tensor | None = None,
    mix: PartialMix | None = None,
) -> Tensor:
    """Apply a prepared MoE to [tokens, hidden] rows and [tokens, k] routes.

    Weights use interleaved gate/up [E,2I,H] (plain up [E,I,H] for clamped
    squared ReLU) and down [E,H,I]. EP balances execution across peers and
    reduces guest gradients to the owners. Gate/up A and down B are shared
    across experts. Pass A/B pairs for gate, up and down in that order,
    omitting gate for squared ReLU. For mixed LoRA, stack each factor on its
    leading adapter axis and pass a nondecreasing slot ID per source token.
    mix adds the shared expert too and requires EP with frozen packed experts.
    """
    if plan._local_mlp is None:
        raise RuntimeError("MoE plan is closed")
    if lora is not None and len(lora) != (6 if plan.activation.gated else 4):
        raise ValueError("Expected an A/B pair for each expert projection")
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
    group = plan.group
    if mix is not None and group is None:
        raise ValueError("sampler mixing requires expert parallelism")
    grad = torch.is_grad_enabled()
    if group is not None and grad and not states.requires_grad:
        # A frozen source may still serve a remote owner. Every participant
        # must enter both collective adjoints.
        states = states.detach().requires_grad_()
    # Model.forward checks sorted slots once for the whole batch. Standalone
    # layer calls can pass hand-built banks and need their own validation.
    batch = expert_batch(group)
    if adapter_slots is not None and batch is None:
        validate_mixed_lora(
            states, gate_up, down, lora, adapter_slots, gated=plan.activation.gated
        )
    params = gate_up, down, gate_up_bias, down_bias, lora
    if batch is not None and batch.replay is not None and mix is None:
        output = batch.replay.run(
            plan, states, expert_ids, scores, adapter_slots, batch, *params
        )
        if output is not None:
            return output
    save = plan.save_preactivation if grad else None
    adapters = lora[0].size(0) if adapter_slots is not None and lora else 1
    if group is None:
        mlp = mixed_mlp if adapter_slots is not None else plan._local_mlp
        return _grouped_routes(
            plan, states, expert_ids, scores, params, adapter_slots, adapters, save, mlp
        )

    from ..kernels.moe.peer.native import PeerBank, native_peer_moe
    from ..kernels.moe.peer.nvlink import peer_moe
    from ..kernels.moe.peer.placement import place_routes
    from ..kernels.moe.peer.replicas import ExpertReload, replicate_experts
    from ..kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

    peer, pool = plan._peer, plan._replicas
    assert peer is not None and pool is not None
    view = peer.for_tokens(states.size(0))
    view.save_preactivation = save
    if mix is not None and save is None:
        view.save_preactivation, view.replay_down = DType.BF16, False
    capture = current_capture()
    max_routes = (
        batch.max_tokens * expert_ids.size(1)
        if batch is not None
        else peer.route.max_slots
    )
    placement = place_routes(
        expert_ids,
        gate_up.shape[0] * group.size(),
        group,
        max_routes,
        adapters=adapters,
        adapter_slots=adapter_slots,
        alignment=128 if peer.align_experts else 1,
        live_tokens=capture.live_tokens if capture is not None else None,
        max_tokens=capture.max_tokens if capture is not None else None,
    )
    view.reload = ExpertReload.for_trainable(pool, placement.replicas, gate_up, down)
    gate_up, down, gate_up_bias, down_bias, lora = replicate_experts(
        placement.replicas, pool, *params, reload=view.reload
    )
    if isinstance(gate_up, PeerBank) and isinstance(down, PeerBank):
        kernel = partial(native_peer_moe, gate_up=gate_up, down=down, mix=mix)
    elif mix is not None:
        raise ValueError("sampler mixing requires frozen experts")
    elif isinstance(gate_up, MXFP8TrainingWeight) and isinstance(
        down, MXFP8TrainingWeight
    ):
        kernel = partial(peer_moe, gate_up=gate_up, down=down)
    else:
        raise ValueError("trainable MXFP8 requires two MXFP8 training banks")
    return kernel(
        states,
        expert_ids,
        scores.float(),
        plan=view,
        placement=placement,
        activation=plan.activation,
        ordered_bf16_sum=plan.ordered_bf16_sum,
        lora=lora,
        adapter_slots=adapter_slots,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
    )


def _grouped_routes(
    plan: MoEPlan,
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    params: _ExpertParams,
    adapter_slots: Tensor | None,
    adapters: int,
    save: DType | None,
    local_mlp: Callable[..., Tensor],
) -> Tensor:
    """Group local rows by expert and adapter, then restore token order."""
    gate_up, down, gate_up_bias, down_bias, lora = params
    options: dict[str, object] = {}
    top_k = expert_ids.size(1)
    keys = expert_ids
    if adapter_slots is not None:
        keys = expert_ids.long() * adapters + adapter_slots[:, None]
    values, order = keys.flatten().sort(stable=True)
    boundaries = torch.arange(
        1, gate_up.shape[0] * adapters + 1, device=expert_ids.device
    )
    ends = torch.searchsorted(values, boundaries).int()
    slot_inverse = torch.empty_like(order)
    slot_inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    if adapter_slots is not None:
        options.update(backend=plan.backend, adapter_ends=ends)
        ends = ends[adapters - 1 :: adapters].contiguous()

    def combine(returned: Tensor) -> Tensor:
        if plan.ordered_bf16_sum:
            from ..kernels.moe.routing.expert_mix import ordered_sum

            return ordered_sum(returned, scores, order, slot_inverse)
        return CombineRows.apply(returned, order, slot_inverse, scores)

    reduced = _project_source(states, lora, adapter_slots) if lora is not None else None
    # Only the single-adapter CuTe kernel gathers source rows inside the gate GEMM.
    fuse_local = plan.backend == "cute" and adapter_slots is None
    if fuse_local:
        options["local_routes"] = order, slot_inverse, top_k
    # A narrow W2 input is cheaper to keep than the per-route output.
    # This applies equally to packed bases, full tuning and mixed adapters.
    replay_down = (
        plan.backend == "cute"
        and save is not None
        and states.size(0) > 0
        and scores.requires_grad
        and down.shape[-1] < down.shape[-2]
    )
    if replay_down:
        options["combine"] = combine
    with torch.profiler.record_function("loom.moe.dispatch"):
        local_x, local_a = states, None
        if not fuse_local or reduced is not None:
            tokens = order // top_k
            if not fuse_local:
                local_x = DispatchRows.apply(states, tokens, slot_inverse, top_k)
            if reduced is not None:
                local_a = DispatchRows.apply(reduced, tokens, slot_inverse, top_k)
    local_y = local_mlp(
        local_x,
        ends,
        gate_up,
        down,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        activation=plan.activation,
        save_preactivation=save,
        lora=lora,
        shared_reduced=local_a,
        **options,
    )
    return local_y if replay_down else combine(local_y)


def reduce_shared_lora_grads(
    lora: tuple[Tensor, ...], group: dist.ProcessGroup | None = None
) -> None:
    """Sum the contributions to replicated source A and down B after accumulation."""
    if group is None:
        return
    for factor in (*lora[:-2:2], lora[-1]):
        if factor.grad is not None:
            grad = factor.grad
            wire = grad.contiguous()
            dist.all_reduce(wire, group=group)
            if wire is not grad:
                grad.copy_(wire)
