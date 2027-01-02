"""Routed experts on one GPU or an explicit expert-parallel process group."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from ..block_scaled_tensor import BlockScaledTensor
from ..flops import FlopBatch, FlopCount
from ..kernels.grouped_linear import shared_adapter_linear
from ..kernels.moe.capture import current_capture
from ..kernels.moe.lora import source_weight
from ..kernels.moe.routing.rows import (
    CombineRows,
    DispatchRows,
    ExpertOutputNorm,
    ExpertRoutes,
)
from ..kernels.moe.weights.blockscaled import (
    NativePeerWeight,
    validate_activation_format,
)
from ..numerics import DType
from .adapter_routing import expert_batch
from .linear import _replay_input, linear_flops
from .mixed_lora import validate_mixed_lora
from .moe_config import MoEActivation, MoEGradKeys

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertWeight
    from ..kernels.moe.peer.native import NativePeerPlan
    from ..kernels.moe.peer.replicas import ReplicaPool

    # Projection weights, biases, adapters and output scales travel together.
    type _ExpertParams = tuple[
        ExpertWeight,
        ExpertWeight,
        Tensor | None,
        Tensor | None,
        tuple[Tensor, ...] | None,
        ExpertOutputNorm | None,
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
        cu = None
        if adapter_slots is not None:
            ids = torch.arange(
                weight.size(0) + 1, device=rows.device, dtype=adapter_slots.dtype
            )
            cu = torch.searchsorted(adapter_slots, ids, out_int32=True)
        capture = current_capture()
        live = capture.live_rows // capture.topk if capture is not None else None
        return shared_adapter_linear(
            rows, weight, cu, live=live, replay=_replay_input(rows, weight)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MoEWorkspace:
    """Capacity of the peer buffers shared across layers on the same mesh."""

    tokens_per_rank: int
    topk: int
    hidden: int
    experts_per_rank: int
    lora_rank: int = 0

    def _prepare(
        self, device: torch.device, group: dist.ProcessGroup
    ) -> tuple[NativePeerPlan, ReplicaPool]:
        dims = self.tokens_per_rank, self.hidden, self.experts_per_rank, self.topk
        if min(dims) <= 0 or self.lora_rank < 0:
            raise ValueError(
                "peer dimensions must be positive and LoRA rank nonnegative"
            )

        from ..hardware import require_peer_access, require_training_gpu
        from ..kernels.moe.peer.native import prepare_native_peer_moe
        from ..kernels.moe.peer.replicas import ReplicaPool

        require_training_gpu(device)
        require_peer_access(group.size())
        peer_plan = prepare_native_peer_moe(
            group,
            device,
            tokens=self.tokens_per_rank,
            topk=self.topk,
            hidden=self.hidden,
            experts_per_rank=self.experts_per_rank,
            rank=max(8, (self.lora_rank + 7) // 8 * 8),
        )
        return peer_plan, ReplicaPool(group)


@dataclass(slots=True, kw_only=True)
class MoEPlan:
    """Execution policy and reusable scratch shared by successive layers."""

    group: dist.ProcessGroup | None
    activation: MoEActivation
    forward_dtype: DType | None
    activation_format: DType | None
    save_preactivation: DType | None
    _local_mlp: Callable[..., Tensor] | None = None
    _backend: str = "cute"
    _peer: NativePeerPlan | None = None
    _replicas: ReplicaPool | None = None

    @property
    def operand_formats(self) -> tuple[DType | None, DType | None]:
        return self.forward_dtype, self.activation_format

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
    forward_dtype: DType | None = None,
    activation_format: DType | None = None,
    save_preactivation: DType | None = DType.MXFP8,
    backend: str = "auto",
    peer: MoEWorkspace | None = None,
    checkpointed_fp4: bool = False,
) -> MoEPlan:
    """Choose expert kernels and communication once, before forwarding any rows.

    For EP, pass both a process group and a peer workspace. Every peer must
    prepare the same capacity and use the plan in the same order. Independent
    concurrent forwards require separate workspaces. Local execution infers
    expert shapes from the current tensors. Compatible layers can share the
    plan. Close it on every rank after the last backward pass.

    The GEMM activation format defaults to forward_dtype. Omit both
    for BF16 tensors or to infer the formats from prepared frozen weights.
    Set forward_dtype=DType.MXFP8 to train with dense or packed tensors.
    For W4A8, pass forward_dtype=DType.MXFP4 and activation_format=DType.MXFP8.
    Built-in CUDA kernels save post-LoRA gate/up in MXFP8 by default. Choose
    BF16 for uncompressed replay or None for ordinary autograd. Set
    checkpointed_fp4 for FP4 models that checkpoint the whole layer and
    retain the down projection during MXFP4 LoRA peer replay.
    """
    device = torch.device(device)
    activation = MoEActivation(activation)
    if forward_dtype is not None:
        forward_dtype = DType(forward_dtype)
        if forward_dtype not in (DType.BF16, DType.MXFP8, DType.MXFP4, DType.NVFP4):
            raise ValueError(f"unsupported expert forward dtype: {forward_dtype}")
        activation_format = (
            DType(activation_format) if activation_format is not None else forward_dtype
        )
        validate_activation_format(forward_dtype, activation_format)
    elif activation_format is not None:
        raise ValueError("activation_format requires forward_dtype")
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if group is not None and group.size() == 1:
        group = None
    if backend not in ("auto", "torch", "cute"):
        raise ValueError("backend must be auto, torch or cute")
    if group is not None and peer is None:
        raise ValueError("expert parallelism requires a peer workspace")
    if device.type != "cuda":
        save_preactivation = None
    peer_plan = replicas = None
    if peer is not None:
        if group is None or backend == "torch":
            raise ValueError("peer routing requires CuTe and an EP group")
        peer_plan, replicas = peer._prepare(device, group)
        if checkpointed_fp4 and forward_dtype == DType.MXFP4 and peer.lora_rank:
            # A layer replay can save the post-LoRA preactivation in BF16
            # instead of both wide LoRA deltas and the activation output.
            save_preactivation = DType.BF16
            peer_plan.replay_down = False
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
        forward_dtype=forward_dtype,
        activation_format=activation_format,
        save_preactivation=save_preactivation,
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
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    lora: tuple[Tensor, ...] | None = None,
    output_norm: ExpertOutputNorm | None = None,
    adapter_slots: Tensor | None = None,
    grad_keys: MoEGradKeys = MoEGradKeys(),
) -> Tensor:
    """Apply a prepared MoE to [tokens, hidden] rows and [tokens, k] routes.

    Each token combines its routes in the supplied top-k order, weighting and
    accumulating in FP32 before casting once to the expert output dtype.

    Weights use interleaved gate/up [E,2I,H] (plain up [E,I,H] for
    squared ReLU) and down [E,H,I]. EP balances execution across peers and
    reduces guest gradients to the owners. Gate/up A and down B are shared
    across experts. Expert LoRA requires frozen gate/up and down weights.
    Pass A/B pairs for gate, up and down in that order,
    omitting gate for squared ReLU. For mixed LoRA, stack each factor on its
    leading adapter axis and pass a nondecreasing slot ID per source token.
    Optional output_norm applies RMSNorm with [E,H] scales before mixing.
    For MXFP8 training, supply a separate key in MoEGradKeys for each
    projection that uses stochastic rounding. Missing keys select nearest rounding.
    """
    mlp = plan._local_mlp
    if mlp is None:
        raise RuntimeError("MoE plan is closed")
    # Prepared frozen banks already carry the arithmetic and rounding sites.
    native = gate_up.operand_formats if isinstance(gate_up, NativePeerWeight) else None
    if native != (down.operand_formats if isinstance(down, NativePeerWeight) else None):
        raise ValueError("both expert banks must use the same native block-scaled path")
    mx_training = plan.forward_dtype == DType.MXFP8 and native is None
    if mx_training:
        if not isinstance(gate_up, Tensor) or not isinstance(down, Tensor):
            raise ValueError("MXFP8 training requires two tensor weights")
    else:
        grad_keys = MoEGradKeys()
        formats = native or (DType.BF16, DType.BF16)
        if plan.forward_dtype is not None and plan.operand_formats != formats:
            weight, activation = formats
            raise ValueError(
                f"MoE plan expects {plan.forward_dtype} weights and {plan.activation_format} activations, "
                f"received {weight} weights and {activation} activations"
            )
        if any(
            isinstance(w, BlockScaledTensor) and w.requires_grad
            for w in (gate_up, down)
        ):
            raise ValueError(
                "trainable packed experts require forward_dtype=DType.MXFP8"
            )
    if lora is not None:
        if len(lora) != (6 if plan.activation.gated else 4):
            raise ValueError("Expected an A/B pair for each expert projection")
        if mx_training or any(
            isinstance(w, Tensor) and w.requires_grad for w in (gate_up, down)
        ):
            raise ValueError("expert LoRA requires frozen gate/up and down weights")
    if (
        expert_ids.ndim != 2
        or expert_ids.shape != scores.shape
        or expert_ids.shape[0] != states.shape[0]
    ):
        raise ValueError(
            "expected expert IDs and route scores of shape [source tokens, top_k]"
        )
    if adapter_slots is None and lora and lora[0].ndim == 3:
        raise ValueError("stacked LoRA factors require one adapter slot per token")
    group = plan.group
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
    if output_norm is not None and output_norm.weight.shape != down.shape[:2]:
        raise ValueError("expected one output normalization vector per expert")
    params = gate_up, down, gate_up_bias, down_bias, lora, output_norm
    if batch is not None and batch.replay is not None:
        output = batch.replay.run(
            plan,
            states,
            expert_ids,
            scores,
            adapter_slots,
            batch,
            params,
            grad_keys,
        )
        if output is not None:
            return output
    save = plan.save_preactivation if grad else None
    adapters = lora[0].size(0) if adapter_slots is not None and lora else 1
    if group is None:
        return _grouped_routes(
            plan,
            states,
            expert_ids,
            scores,
            params,
            adapter_slots,
            adapters,
            save,
            mlp,
            grad_keys,
        )

    from ..kernels.moe.peer.native import peer_moe
    from ..kernels.moe.peer.placement import place_routes
    from ..kernels.moe.peer.replicas import ExpertReload, Replicas, replicate_experts

    peer, pool = plan._peer, plan._replicas
    assert peer is not None and pool is not None
    view = peer.for_tokens(states.size(0))
    view.save_preactivation = save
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
        live_rows=(capture.live_rows, capture.max_rows)
        if capture is not None
        else None,
    )
    replicas = Replicas(placement.replicas.contiguous(), pool)
    if mx_training:
        # MXFP8 stages one projection at a time and reuses the buffer for dW.
        view.replicas = replicas
    elif output_norm is None:
        view.reload = ExpertReload.for_trainable(pool, replicas.ids, gate_up, down)
    gate_up, down, gate_up_bias, down_bias, lora, output_norm = replicate_experts(
        replicas, *params, reload=view.reload, defer_weights=view.replicas is not None
    )
    return peer_moe(
        states,
        expert_ids,
        scores.float(),
        gate_up,
        down,
        lora=lora,
        adapter_slots=adapter_slots,
        plan=view,
        forward_dtype=plan.forward_dtype,
        grad_keys=grad_keys,
        placement=placement,
        activation=plan.activation,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        output_norm=output_norm,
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
    grad_keys: MoEGradKeys,
) -> Tensor:
    """Group local rows by expert and adapter, then restore token order."""
    gate_up, down, gate_up_bias, down_bias, lora, output_norm = params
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
        options["adapter_ends"] = ends
        ends = ends[adapters - 1 :: adapters].contiguous()

    reduced = _project_source(states, lora, adapter_slots) if lora is not None else None
    # The CuTe gate can gather tokens even when adapters subdivide each expert.
    fuse_local = plan.backend == "cute"
    if fuse_local:
        options["routes"] = ExpertRoutes(order, slot_inverse, scores)
        options["output_norm"] = output_norm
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
        forward_dtype=plan.forward_dtype,
        save_preactivation=save,
        lora=lora,
        shared_reduced=local_a,
        grad_keys=grad_keys,
        **options,
    )
    if fuse_local:
        return local_y
    if output_norm is not None:
        local_y = output_norm(local_y, ends)
    return CombineRows.apply(local_y, order, slot_inverse, scores)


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
