"""Routed gated experts on one GPU or an explicit expert-parallel process group."""

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Callable

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ..kernels.routed_rows import CombineRows, DispatchRows, PermuteRows
from .moe_config import MoEActivation


def _exchange(rows, send, receive, group, fp8):
    if fp8:
        from ..kernels.ep_transport import encode_rows, decode_rows

        wire = encode_rows(rows)
    else:
        wire = rows.contiguous()
    out = wire.new_empty(sum(receive), *wire.shape[1:])
    dist.all_to_all_single(out, wire, receive, send, group)
    return decode_rows(out, rows.size(1), rows.dtype) if fp8 else out


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, send, receive, group, fp8):
        ctx.send, ctx.receive, ctx.group, ctx.fp8 = send, receive, group, fp8
        return _exchange(rows, send, receive, group, fp8)

    @staticmethod
    def backward(ctx, grad):
        # Compressed communication uses a straight-through adjoint: exchange
        # the actual upstream gradient with a freshly computed per-row scale.
        return (
            _exchange(grad, ctx.receive, ctx.send, ctx.group, ctx.fp8),
            None,
            None,
            None,
            None,
        )


class _AfterExchange(torch.autograd.Function):
    """Order the two collective adjoints even when a rank owns no active experts."""

    @staticmethod
    def forward(ctx, payload, earlier_exchange):
        # This edge is only for autograd scheduling. No GPU data moves or waits.
        return payload

    @staticmethod
    def backward(ctx, grad):
        return grad, None


@dataclass
class _Routes:
    order: torch.Tensor
    local_order: torch.Tensor | None
    ends: torch.Tensor
    send: list[int]
    receive: list[int]


def _plan(ids, local_experts, group, source_start_rank=None):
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


def _invert(permutation):
    inverse = torch.empty_like(permutation)
    inverse.scatter_(
        0, permutation, torch.arange(permutation.numel(), device=permutation.device)
    )
    return inverse


def _project_source(rows, lora):
    gate_a, _, up_a, _, _, _ = lora
    with torch.profiler.record_function("loom.moe.source_lora_A"):
        return F.linear(rows, torch.cat((gate_a, up_a)).to(rows.dtype))


def routed_moe(
    states,
    expert_ids,
    scores,
    gate_up,
    down,
    *,
    activation=MoEActivation.SWIGLU,
    gate_up_bias=None,
    down_bias=None,
    lora=None,
    group=None,
    schedule="serial",
    projection_stream=None,
    backend="auto",
    persistent_plan=None,
    scatter_plan=None,
    peer_plan=None,
    local_mlp: Callable | None = None,
    kernel_options=None,
    wire_dtype="bf16",
    events=None,
):
    """Evaluate a gated MoE for [tokens, hidden] states and [tokens, k] IDs and scores.

    group=None runs locally. Pass an explicit EP process group to shard experts.
    Hidden width, intermediate width, expert count and top-k come from the inputs.
    Weights use [E,2I,H] interleaved gate/up and [E,H,I] down. Optional biases
    use [E,2I] and [E,H]. The activation selects the model's gating formula.

    Each rank owns a contiguous interval of experts. Gate and up A and down B
    are replicated across the group. Sum their gradients once after accumulation.
    The local MLP takes interleaved gate/up weights. Both base tensors can also
    be frozen InklingPackedWeight objects. All ranks must use matching schedules.
    """
    activation = MoEActivation(activation)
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
            gate_up,
            down,
            plan=scatter_plan,
            activation=activation,
            **(kernel_options or {}),
        )
    if scatter_plan is not None:
        raise ValueError("scatter_plan requires the scatter backend")
    if backend == "persistent":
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
        raise ValueError("backend must be auto, torch, cute, persistent or scatter")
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
    options = {**(kernel_options or {}), "activation": activation}
    if gate_up_bias is not None:
        options["gate_up_bias"] = gate_up_bias
    if down_bias is not None:
        options["down_bias"] = down_bias
    if peer_plan is not None:
        from ..kernels.nvlink_moe import peer_moe

        if group is None or peer_plan.group is not group or schedule != "serial" or fp8:
            raise ValueError(
                "direct peer routing requires its prepared EP group, serial schedule and BF16 wire"
            )
        if events is not None:
            events["start"] = torch.cuda.Event(enable_timing=True)
            events["start"].record()
        return peer_moe(
            states,
            expert_ids,
            scores,
            gate_up,
            down,
            plan=peer_plan,
            lora=lora,
            local_mlp=local_mlp,
            options=options,
        )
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
    parallel = lora is not None and schedule in ("overlap", "pipeline")
    if parallel and (not states.is_cuda or projection_stream is None):
        raise ValueError(
            "overlap requires a CUDA projection stream on the states device"
        )

    def mark(name):
        if events is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[name] = event

    def project():
        mark("A_start")
        result = _project_source(states, lora)
        mark("A_end")
        return result

    mark("start")
    routes = _plan(expert_ids, local_experts, group)
    top_k = expert_ids.size(1)
    tokens = routes.order // top_k
    slot_inverse = _invert(routes.order)
    recv_inverse = (
        _invert(routes.local_order) if routes.local_order is not None else None
    )

    def dispatch(rows):
        return DispatchRows.apply(rows, tokens, slot_inverse, top_k)

    def local_order(rows):
        return (
            rows
            if routes.local_order is None
            else PermuteRows.apply(rows, routes.local_order, recv_inverse)
        )

    def exchange(tensor, compressed=False):
        return (
            tensor
            if group is None
            else _Exchange.apply(tensor, routes.send, routes.receive, group, compressed)
        )

    if lora is not None and not parallel:
        reduced = project()
    if lora is not None and schedule == "packed":
        send_rows = dispatch(torch.cat((states, reduced), dim=1))
    else:
        send_rows = dispatch(states)
    if parallel:
        main = torch.cuda.current_stream(states.device)
        # Capture input readiness before enqueuing the wide NCCL transfer.
        projection_stream.wait_stream(main)
    mark("dispatch_start")
    with torch.profiler.record_function("loom.moe.dispatch"):
        incoming = exchange(send_rows, fp8)
    mark("dispatch_end")

    def exchange_reduced(values):
        payload = _AfterExchange.apply(dispatch(values), incoming)
        return local_order(exchange(payload))

    if parallel:
        with torch.cuda.stream(projection_stream):
            for tensor in (states, lora[0], lora[2]):
                tensor.record_stream(projection_stream)
            reduced = project()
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
        if pipeline:
            local_a = routed_a
            options = {**options, "projection_stream": projection_stream}
            if not local_x.size(0):
                main.wait_stream(projection_stream)
            local_a.record_stream(main)
        elif lora is not None:
            if parallel:
                main.wait_stream(projection_stream)
                reduced.record_stream(main)
            local_a = exchange_reduced(reduced)
    local_y = local_mlp(
        local_x,
        routes.ends,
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
    return CombineRows.apply(returned, routes.order, slot_inverse, scores)


def reduce_shared_lora_grads(lora, group=None):
    """Sum the contributions to replicated source A and down B after accumulation."""
    if group is None:
        return
    for factor in (lora[0], lora[2], lora[5]):
        if factor.grad is not None:
            dist.all_reduce(factor.grad, group=group)
