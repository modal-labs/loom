"""Routed gated experts on one GPU or an explicit expert-parallel process group."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Callable, cast

import torch
import torch.distributed as dist
from torch import Tensor

from ..kernels.autograd import Function, FunctionCtx
from ..kernels.routed_rows import CombineRows, DispatchRows, PermuteRows
from .linear import project_lora_a
from .moe_config import MoEActivation

if TYPE_CHECKING:
    from ..kernels.cute_moe import ExpertBank as ExpertWeight
    from ..kernels.nvfp4_peer_moe import NativePeerPlan
    from ..kernels.nvlink_moe import PeerPlan
    from ..kernels.persistent_moe import PersistentPlan
    from ..kernels.scatter_moe import ScatterPlan


def _exchange(
    rows: Tensor,
    send: Sequence[int],
    receive: Sequence[int],
    group: dist.ProcessGroup,
    fp8: bool,
) -> Tensor:
    if fp8:
        from ..kernels.ep_transport import decode_rows, encode_rows

        wire = encode_rows(rows)
    else:
        wire = rows.contiguous()
    out = wire.new_empty(sum(receive), *wire.shape[1:])
    dist.all_to_all_single(out, wire, receive, send, group)
    return decode_rows(out, rows.size(1), rows.dtype) if fp8 else out


class _ExchangeContext(FunctionCtx):
    send: Sequence[int]
    receive: Sequence[int]
    group: dist.ProcessGroup
    fp8: bool


class _Exchange(Function):
    @staticmethod
    def forward(
        ctx: _ExchangeContext,
        rows: Tensor,
        send: Sequence[int],
        receive: Sequence[int],
        group: dist.ProcessGroup,
        fp8: bool,
    ) -> Tensor:
        ctx.send, ctx.receive, ctx.group, ctx.fp8 = send, receive, group, fp8
        return _exchange(rows, send, receive, group, fp8)

    @staticmethod
    def backward(ctx: _ExchangeContext, grad: Tensor) -> tuple[Tensor | None, ...]:
        # Compressed communication uses a straight-through adjoint: exchange
        # the actual upstream gradient with a freshly computed per-row scale.
        return (
            _exchange(grad, ctx.receive, ctx.send, ctx.group, ctx.fp8),
            None,
            None,
            None,
            None,
        )


class _AfterExchange(Function):
    """Order the two collective adjoints even when a rank owns no active experts."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        payload: Tensor,
        earlier_exchange: Tensor,
    ) -> Tensor:
        # This edge is only for autograd scheduling. No GPU data moves or waits.
        return payload

    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        return grad, None


@dataclass
class _Routes:
    order: torch.Tensor
    local_order: torch.Tensor | None
    ends: torch.Tensor
    send: list[int]
    receive: list[int]


def _plan(
    ids: Tensor,
    local_experts: int,
    group: dist.ProcessGroup | None,
    source_start_rank: int | None = None,
) -> _Routes:
    flat = ids.flatten()
    if group is None:
        values, order = flat.sort(stable=True)
        boundaries = torch.arange(1, local_experts + 1, device=ids.device)
        ends = torch.searchsorted(values, boundaries).int()
        return _Routes(order, None, ends, [], [])
    world = dist.get_world_size(group)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=world * local_experts).reshape(
        world, local_experts
    )
    # Each destination needs just its count for each local expert on each source.
    # The send within each peer is expert-sorted, so no per-token IDs cross NVLink.
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts, group=group)
    totals = torch.stack((counts.sum(1), received.sum(1))).cpu().tolist()
    expert_ids = torch.arange(local_experts, device=ids.device)
    if source_start_rank is None:
        local_ids = expert_ids.repeat(world)
    else:
        # Keep expert groups intact but start each receiver's reads at a
        # different peer. All rows from one source stay in token order.
        source_ids = (
            torch.arange(world, device=ids.device) - source_start_rank
        ) % world
        local_ids = (expert_ids[None, :] * world + source_ids[:, None]).flatten()
    recv_ids = local_ids.repeat_interleave(
        received.flatten(), output_size=sum(totals[1])
    )
    local_order = torch.argsort(recv_ids, stable=True)
    ends = received.sum(0).cumsum(0, dtype=torch.int32)
    return _Routes(order, local_order, ends, *totals)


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
    *,
    use_cute: bool = True,
) -> Tensor:
    gate_a, _, up_a, _, _, _ = lora
    with torch.profiler.record_function("loom.moe.source_lora_A"):
        if adapter_slots is not None:
            from .mixed_lora import project_by_adapter

            return project_by_adapter(
                rows, torch.cat((gate_a, up_a), dim=1), adapter_slots, use_cute=use_cute
            )
        return project_lora_a(rows, torch.cat((gate_a, up_a)).to(rows.dtype))


def moe_fn(
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    lora: tuple[Tensor, ...] | None = None,
    adapter_slots: Tensor | None = None,
    group: dist.ProcessGroup | None = None,
    schedule: str = "serial",
    projection_stream: torch.cuda.Stream | None = None,
    backend: str = "auto",
    persistent_plan: PersistentPlan | None = None,
    scatter_plan: ScatterPlan | None = None,
    peer_plan: PeerPlan | NativePeerPlan | None = None,
    local_mlp: Callable[..., Tensor] | None = None,
    kernel_options: dict[str, Any] | None = None,
    wire_dtype: str = "bf16",
    ordered_bf16_sum: bool = False,
    events: dict[str, torch.cuda.Event] | None = None,
) -> Tensor:
    """Evaluate a gated MoE for [tokens, hidden] states and [tokens, k] IDs and scores.

    Peer plans pipeline NVLink reads with gate/up GEMMs by default. Leave the
    all-to-all schedule at its default and tune gate_chunk_rows on the plan.
    BF16 and MXFP8 use a PeerPlan. For frozen MXFP4 or NVFP4 banks, use the packed
    workspace for source-side quantization, direct gate/up gather and down
    scatter, and the corresponding MXFP8 communication in backward.
    group=None runs locally. Pass an explicit EP process group to shard experts.
    Hidden width, intermediate width, expert count and top-k come from the inputs.
    Weights use [E,2I,H] interleaved gate/up and [E,H,I] down. Optional biases
    use [E,2I] and [E,H]. The activation selects the model's gating formula.

    Set ordered_bf16_sum to round after each weighted term and each addition
    in the supplied top-k order. The default accumulates the mixture in FP32.

    Each rank owns a contiguous interval of experts. Gate and up A and down B
    are replicated across the group. Sum their gradients once after accumulation.
    For mixed LoRA, stack each of the six factors on a leading adapter axis and
    pass nondecreasing int32 or int64 adapter_slots [tokens]. Each route for a source token
    uses the same slot, with slot numbering shared by all expert-parallel ranks.
    The torch and cute paths group rows by expert and then adapter. Custom
    local_mlp functions receive both the usual expert ends and adapter_ends
    containing one end per (local expert, adapter) subgroup.
    The local MLP takes interleaved gate/up weights. Both base tensors can also
    be frozen InklingPackedWeight objects. All ranks must use matching schedules.
    """
    activation = MoEActivation(activation)
    if peer_plan is not None and backend == "auto":
        backend = "peer"
    if ordered_bf16_sum and (
        states.dtype != torch.bfloat16 or backend in ("scatter", "persistent")
    ):
        raise ValueError(
            "ordered BF16 accumulation requires BF16 states with grouped or peer routing"
        )
    if adapter_slots is None and lora and lora[0].ndim == 3:
        raise ValueError("stacked LoRA factors require one adapter slot per token")
    if backend in {"peer", "nvfp4-peer"}:
        from ..kernels.nvlink_moe import PeerPlan

        if isinstance(peer_plan, PeerPlan):
            # BF16 and MXFP8 use the same grouped projection and adjoint as local CuTe.
            backend = "cute"
    if backend in {"peer", "nvfp4-peer"}:
        from ..kernels.blockscaled_moe import NativeFP4Weight
        from ..kernels.nvfp4_peer_moe import NativePeerPlan, fp4_peer_moe

        if (
            not isinstance(peer_plan, NativePeerPlan)
            or peer_plan.route.group is not group
        ):
            raise ValueError("prepare a native FP4 plan for this EP group")
        if (
            wire_dtype != "bf16"
            or schedule != "serial"
            or any(
                v is not None
                for v in (
                    local_mlp,
                    persistent_plan,
                    scatter_plan,
                    projection_stream,
                )
            )
            or kernel_options
        ):
            raise ValueError(
                "the FP4 peer backend owns communication and uses shared-outer LoRA"
            )
        if torch.is_grad_enabled() and not states.requires_grad:
            # Every owner must participate in the input-gradient exchange.
            states = states.detach().requires_grad_()
        return fp4_peer_moe(
            states,
            expert_ids,
            scores.float(),
            cast(NativeFP4Weight, gate_up),
            cast(NativeFP4Weight, down),
            lora=lora,
            adapter_slots=adapter_slots,
            gate_up_bias=gate_up_bias,
            down_bias=down_bias,
            ordered_bf16_sum=ordered_bf16_sum,
            plan=peer_plan,
            activation=activation,
            events=events,
        )
    if adapter_slots is not None:
        from .mixed_lora import validate_mixed_lora

        validate_mixed_lora(states, gate_up, down, lora, adapter_slots)
        if backend in ("scatter", "persistent") or (
            peer_plan is not None and backend != "cute"
        ):
            raise ValueError("mixed adapters require the torch, cute, or peer backend")
    if backend == "scatter":
        if scatter_plan is None or group is None or scatter_plan.group is not group:
            raise ValueError("prepare a scatter plan for this EP process group")
        if (
            any(
                v is not None
                for v in (
                    persistent_plan,
                    peer_plan,
                    local_mlp,
                    gate_up_bias,
                    down_bias,
                    lora,
                    projection_stream,
                    events,
                )
            )
            or wire_dtype != "bf16"
            or schedule != "serial"
            or set(kernel_options or {}) - {"scatter_forward"}
        ):
            raise ValueError(
                "the scatter backend takes bias-free BF16 banks, owns communication "
                "and accepts the scatter_forward kernel option"
            )
        from ..kernels.scatter_moe import scatter_moe

        return scatter_moe(
            states,
            expert_ids,
            scores,
            cast(Tensor, gate_up),
            cast(Tensor, down),
            plan=scatter_plan,
            activation=activation,
            **(kernel_options or {}),
        )
    if scatter_plan is not None:
        raise ValueError("scatter_plan requires the scatter backend")
    if backend == "persistent":
        from ..kernels.inkling_quant import InklingPackedWeight
        from ..kernels.persistent_moe import persistent_moe

        if (
            persistent_plan is None
            or persistent_plan.group is not group
            or persistent_plan.activation != activation
        ):
            raise ValueError(
                "prepare a persistent plan for this process group and activation"
            )
        if (
            any(
                v is not None
                for v in (
                    local_mlp,
                    gate_up_bias,
                    down_bias,
                    projection_stream,
                    events,
                    peer_plan,
                )
            )
            or kernel_options
            or wire_dtype != "bf16"
            or schedule != "serial"
        ):
            raise ValueError(
                "the persistent backend takes bias-free banks and schedules its own communication"
            )
        if not isinstance(gate_up, (Tensor, InklingPackedWeight)) or not isinstance(
            down, (Tensor, InklingPackedWeight)
        ):
            raise ValueError(
                "the persistent backend requires BF16 or packed expert weights"
            )
        return persistent_moe(
            states, expert_ids, scores, gate_up, down, plan=persistent_plan, lora=lora
        )
    if persistent_plan is not None:
        raise ValueError("persistent_plan requires the persistent backend")
    if group is not None and dist.get_world_size(group) == 1:
        group = None
    if wire_dtype not in ("bf16", "fp8") or (
        wire_dtype == "fp8" and not states.is_cuda
    ):
        raise ValueError("wire_dtype must be bf16, or fp8 on a CUDA device")
    fp8 = wire_dtype == "fp8"
    if schedule not in ("serial", "overlap", "packed", "pipeline"):
        raise ValueError("schedule must be serial, overlap, packed or pipeline")
    if (
        expert_ids.ndim != 2
        or expert_ids.shape != scores.shape
        or expert_ids.shape[0] != states.shape[0]
    ):
        raise ValueError(
            "expected expert IDs and route scores of shape [source tokens, top_k]"
        )
    if backend not in ("auto", "torch", "cute"):
        raise ValueError(
            "backend must be auto, torch, cute, persistent, scatter or peer"
        )
    if local_mlp is None:
        if backend == "auto":
            sm100 = (
                states.is_cuda
                and torch.cuda.get_device_capability(states.device)[0] == 10
            )
            backend = "cute" if sm100 and find_spec("quack") is not None else "torch"
        if backend == "torch":
            from ..kernels.torch_moe import torch_mlp as local_mlp

            if kernel_options or schedule == "pipeline":
                raise ValueError("a CuTe kernel schedule requires the cute backend")
        else:
            from ..kernels.cute_moe import routed_mlp as local_mlp
    options: dict[str, Any] = {**(kernel_options or {}), "activation": activation}
    if adapter_slots is not None:
        from ..kernels.torch_moe import torch_mlp

        if states.is_cuda:
            from ..kernels.cute_moe import routed_mlp

        if local_mlp is torch_mlp or (states.is_cuda and local_mlp is routed_mlp):
            from .mixed_lora import mixed_mlp

            options["backend"] = "torch" if local_mlp is torch_mlp else "cute"
            local_mlp = mixed_mlp
    if gate_up_bias is not None:
        options["gate_up_bias"] = gate_up_bias
    if down_bias is not None:
        options["down_bias"] = down_bias
    if peer_plan is not None:
        from ..kernels.nvlink_moe import PeerPlan, peer_moe

        if not isinstance(peer_plan, PeerPlan):
            raise ValueError("a native FP4 peer plan requires the peer backend")
        if group is None or peer_plan.group is not group or schedule != "serial" or fp8:
            raise ValueError(
                "direct peer routing requires its prepared EP group, serial schedule and BF16 wire"
            )
        if events is not None:
            events["start"] = torch.cuda.Event(enable_timing=True)
            events["start"].record()
        if torch.is_grad_enabled() and not states.requires_grad:
            states = states.detach().requires_grad_()
        return peer_moe(
            states,
            expert_ids,
            scores.float(),
            gate_up,
            down,
            plan=peer_plan,
            lora=lora,
            local_mlp=local_mlp,
            options=options,
            ordered_bf16_sum=ordered_bf16_sum,
            adapter_slots=adapter_slots,
        )
    if group is not None and torch.is_grad_enabled() and not states.requires_grad:
        # A frozen source can still serve trainable rows from a peer. Every rank
        # must enter the dispatch adjoint when a peer needs an input gradient.
        states = states.detach().requires_grad_()
    local_experts = gate_up.shape[0]
    pipeline = schedule == "pipeline"
    if pipeline and (
        lora is None
        or not (
            options.get("schedule") == "adapter"
            or getattr(gate_up, "native_blockscaled", False)
        )
    ):
        raise ValueError(
            "pipeline requires shared LoRA and the adapter epilogue or a native block-scaled bank"
        )
    if lora is None or schedule not in ("overlap", "pipeline"):
        projection_stream = None
    elif not states.is_cuda or projection_stream is None:
        raise ValueError(
            "overlap requires a CUDA projection stream on the states device"
        )

    def mark(name: str) -> None:
        if events is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[name] = event

    def project(lora: tuple[Tensor, ...]) -> Tensor:
        mark("A_start")
        result = _project_source(
            states,
            lora,
            adapter_slots,
            use_cute=options.get("backend", backend) != "torch",
        )
        mark("A_end")
        return result

    mark("start")
    if adapter_slots is None:
        routes = _plan(expert_ids, local_experts, group)
        expert_ends = routes.ends
    else:
        # The count exchange and sort handle (expert, adapter) just like a
        # single expert ID. Consecutive subgroups share the same base weights.
        assert lora is not None
        num_adapters = lora[0].size(0)
        keys = expert_ids.long() * num_adapters + adapter_slots[:, None]
        routes = _plan(keys, local_experts * num_adapters, group)
        options["adapter_ends"] = routes.ends
        expert_ends = routes.ends[num_adapters - 1 :: num_adapters].contiguous()
    top_k = expert_ids.size(1)
    tokens = routes.order // top_k
    slot_inverse = _invert(routes.order)
    recv_inverse = (
        _invert(routes.local_order) if routes.local_order is not None else None
    )

    def dispatch(rows: Tensor) -> Tensor:
        return DispatchRows.apply(rows, tokens, slot_inverse, top_k)

    def local_order(rows: Tensor) -> Tensor:
        return (
            rows
            if routes.local_order is None
            else PermuteRows.apply(rows, routes.local_order, recv_inverse)
        )

    def exchange(tensor: Tensor, compressed: bool = False) -> Tensor:
        return (
            tensor
            if group is None
            else _Exchange.apply(tensor, routes.send, routes.receive, group, compressed)
        )

    if lora is not None and projection_stream is None:
        reduced = project(lora)
    if lora is not None and schedule == "packed":
        send_rows = dispatch(torch.cat((states, reduced), dim=1))
    else:
        send_rows = dispatch(states)
    if projection_stream is not None:
        main = torch.cuda.current_stream(states.device)
        # Capture input readiness before enqueuing the wide NCCL transfer.
        projection_stream.wait_stream(main)
    mark("dispatch_start")
    with torch.profiler.record_function("loom.moe.dispatch"):
        incoming = exchange(send_rows, fp8)
    mark("dispatch_end")

    def exchange_reduced(values: Tensor) -> Tensor:
        payload = _AfterExchange.apply(dispatch(values), incoming)
        return local_order(exchange(payload))

    if projection_stream is not None and lora is not None:
        with torch.cuda.stream(projection_stream):
            for tensor in (states, lora[0], lora[2]):
                tensor.record_stream(projection_stream)
            if adapter_slots is not None:
                adapter_slots.record_stream(projection_stream)
            reduced = project(lora)
            if pipeline:
                # The narrow exchange can run alongside the main-stream W13 GEMM.
                # Its first consumer joins this stream in the low-rank expansion.
                tokens.record_stream(projection_stream)
                if routes.local_order is not None:
                    routes.local_order.record_stream(projection_stream)
                slot_inverse.record_stream(projection_stream)
                if recv_inverse is not None:
                    recv_inverse.record_stream(projection_stream)
                routed_a = exchange_reduced(reduced)
    local_rows = local_order(incoming)
    local_a = None
    if lora is not None and schedule == "packed":
        local_x, local_a = local_rows.split((states.size(1), reduced.size(1)), dim=1)
        local_x, local_a = local_x.contiguous(), local_a.contiguous()
    else:
        local_x = local_rows
        if pipeline and projection_stream is not None:
            local_a = routed_a
            options = {**options, "projection_stream": projection_stream}
            if not local_x.size(0):
                main.wait_stream(projection_stream)
            local_a.record_stream(main)
        elif lora is not None:
            if projection_stream is not None:
                main.wait_stream(projection_stream)
                reduced.record_stream(main)
            local_a = exchange_reduced(reduced)
    # Each backend accepts a different subset of weights and keyword options.
    local_y = cast(Callable[..., Tensor], local_mlp)(
        local_x,
        expert_ends,
        gate_up,
        down,
        lora=lora,
        shared_reduced=local_a,
        **options,
    )
    returned = local_y
    if group is not None:
        peer_order = PermuteRows.apply(local_y, recv_inverse, routes.local_order)
        returned = _Exchange.apply(peer_order, routes.receive, routes.send, group, fp8)
    if ordered_bf16_sum:
        if returned.is_cuda:
            from ..kernels.expert_mix import MixExperts

            return MixExperts.apply(
                returned.contiguous(),
                scores.contiguous(),
                routes.order,
                slot_inverse,
                None,
                expert_ids.contiguous(),
            )
        terms = returned.index_select(0, slot_inverse).view(*scores.shape, -1)
        terms = (terms * scores.unsqueeze(-1)).to(torch.bfloat16)
        out = terms[:, 0]
        for term in terms.unbind(dim=1)[1:]:
            out = out + term
        return out
    return CombineRows.apply(returned, routes.order, slot_inverse, scores)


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


routed_moe = moe_fn
