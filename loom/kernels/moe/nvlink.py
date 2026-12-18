"""Direct peer gathers for routed MoE on a single peer-addressable NVLink fabric."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2
from .peer_pipeline import GateWaves, stage_waves

if TYPE_CHECKING:
    from torch._C._distributed_c10d import _SymmetricMemory

    from .cute_mlp import ExpertBank
    from .placement import Placement


# Small batches benefit more from starting the first gate wave immediately.
_MIN_STAGE_BYTES = 256 << 20


@triton.jit
def _first_route(
    Source: tl.tensor, First: tl.tensor, n: tl.tensor, K: tl.constexpr, EP: tl.constexpr
) -> None:
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    route = tl.load(Source + i, i < n, -1)
    token = (route & 0xFFFFFFFF) // K
    peer = (route >> 32).to(tl.int32)
    # All copies are bitwise identical. Choose one destination deterministically.
    tl.atomic_min(First + token * EP + peer, i, route >= 0, sem="relaxed")


@triton.jit
def _fetch_tokens(
    Ptrs: tl.tensor,
    First: tl.tensor,
    Out: tl.tensor,
    Low: tl.tensor,
    rank: tl.tensor,
    low_offset: tl.int64,
    EP: tl.constexpr,
    W: tl.constexpr,
    LOW: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0)
    peer = i % (EP - 1)
    peer += (peer >= rank).to(tl.int32)
    token = i // (EP - 1)
    first = tl.load(First + token * EP + peer)
    if first == 0x7FFFFFFF:
        return
    base = tl.load(Ptrs + peer).to(tl.pointer_type(tl.bfloat16))
    base = tl.multiple_of(base, 16)
    out = Out + first.to(tl.int64) * W
    col = tl.arange(0, BLOCK)
    tl.store(
        out + col, tl.load(base + token.to(tl.int64) * W + col, col < W, 0), col < W
    )
    if LOW:
        j = tl.arange(0, next_power_of_2(LOW))
        y = tl.load(base + low_offset + token.to(tl.int64) * LOW + j, j < LOW, 0)
        target = Low + first.to(tl.int64) * LOW
        tl.store(target + j, y, j < LOW)


def _stage_remote_rows(
    plan: PeerPlan,
    source: Tensor,
    topk: int,
    out: Tensor,
    low: Tensor,
    low_offset: int,
) -> Tensor | None:
    """Pull a remote token and its LoRA features into its first expert row.

    Reuse the dispatch output itself. Only an int32 row index per token and
    peer lives across the gate waves. Packed gates already pull compressed
    records and don't have a persistent row layout across waves.
    """
    ep = plan.group.size()
    if not 1 < ep <= topk or out.nbytes <= _MIN_STAGE_BYTES:
        return None

    rank = plan.group.rank()
    # A peer's last source token may be this rank's only remote assignment.
    # Index by the shared source capacity, independent of local row count.
    tokens = plan.max_slots // topk
    first = source.new_full((tokens, ep), 0x7FFFFFFF, dtype=torch.int32)
    _first_route[(triton.cdiv(source.numel(), 256),)](
        source, first, source.numel(), topk, ep
    )
    _fetch_tokens[(tokens * (ep - 1),)](
        plan.pointers,
        first,
        out,
        low,
        rank,
        low_offset,
        ep,
        out.size(1),
        low.size(1),
        next_power_of_2(out.size(1)),
        num_warps=4,
    )
    return first


@triton.jit
def _pull(
    Ptrs: tl.tensor,
    Map: tl.tensor,
    Out: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    Low: tl.tensor = None,
    low_offset: tl.int64 = 0,
    LOW: tl.constexpr = 0,
    First: tl.tensor = None,
    rank: tl.tensor = 0,
    EP: tl.constexpr = 1,
    start: tl.tensor = 0,
) -> None:
    row = tl.program_id(0).to(tl.int64) + start
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = tl.load(Map + row)
    valid = addr >= 0
    addr = tl.maximum(addr, 0)
    peer = addr >> 32
    token = (addr & 0xFFFFFFFF) // K
    base = tl.load(Ptrs + peer).to(tl.pointer_type(tl.bfloat16))
    if LOW:
        base = tl.multiple_of(base, 16)
    ptr = base + token * W
    shared = base + low_offset + token * LOW
    if First is not None:
        # The first remote row was populated before any wave. Never write
        # it here, as another thread may already be copying from it.
        first = tl.load(First + token * EP + peer)
        if valid & (peer != rank) & (first == row):
            return
        offset = first.to(tl.int64)
        ptr = tl.where(peer == rank, ptr, Out + offset * W)
        if LOW:
            shared = tl.where(peer == rank, shared, Low + offset * LOW)
    x = tl.load(ptr + col, valid & (col < W), 0)
    if LOW:
        j = tl.program_id(1) * BLOCK + tl.arange(0, min(BLOCK, next_power_of_2(LOW)))
        y = tl.load(shared + j, valid & (j < LOW), 0)
        tl.store(Low + row * LOW + j, y, j < LOW)
    tl.store(Out + row * W + col, x, col < W)


@triton.jit
def _pull_sum(
    Ptrs: tl.tensor,
    Map: tl.tensor,
    Scores: tl.tensor,
    Out: tl.tensor,
    Saved: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    WEIGHT: tl.constexpr,
    SAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    ORDERED: tl.constexpr = False,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = row * K + tl.arange(0, next_power_of_2(K))
    valid_route = slot < (row + 1) * K
    addr = tl.load(Map + slot, valid_route, 0)
    bases = tl.load(Ptrs + (addr >> 32))
    offsets = (addr & 0xFFFFFFFF) * W
    ptrs = (bases[:, None] + 2 * (offsets[:, None] + col[None, :])).to(
        tl.pointer_type(tl.bfloat16)
    )
    mask = valid_route[:, None] & (col[None, :] < W)
    x = tl.load(ptrs, mask, 0)
    if SAVE:
        tl.store(Saved + slot[:, None] * W + col[None, :], x, mask)
    values = x.to(tl.float32)
    if WEIGHT:
        values *= tl.load(Scores + slot, valid_route, 0)[:, None]
    if ORDERED:
        total = tl.full((BLOCK,), 0, tl.float32)
        for i in tl.static_range(K):
            term = tl.sum(tl.where((slot == row * K + i)[:, None], values, 0.0), axis=0)
            total = (
                (total + term.to(tl.bfloat16).to(tl.float32))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
    else:
        total = tl.sum(values, axis=0)
    tl.store(Out + row * W + col, total, col < W)


@triton.jit
def _pull_weighted_dy(
    Ptrs: tl.tensor,
    WeightPtrs: tl.tensor,
    Map: tl.tensor,
    Out: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = tl.load(Map + row)
    valid = addr >= 0
    addr = tl.maximum(addr, 0)
    peer = addr >> 32
    slot = addr & 0xFFFFFFFF
    base = tl.load(Ptrs + peer).to(tl.pointer_type(tl.bfloat16))
    weights = tl.load(WeightPtrs + peer).to(tl.pointer_type(tl.float32))
    grad = tl.load(base + (slot // K) * W + col, valid & (col < W), 0).to(tl.float32)
    tl.store(Out + row * W + col, grad * tl.load(weights + slot, valid, 0), col < W)


@triton.jit
def _dots(
    Dy: tl.tensor,
    Saved: tl.tensor,
    Out: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr = False,
) -> None:
    slot = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    a = tl.load(Dy + (slot // K) * W + col, col < W, 0).to(tl.float32)
    b = tl.load(Saved + slot * W + col, col < W, 0).to(tl.float32)
    product = a * b
    if ROUND_PRODUCT:
        product = product.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + slot, tl.sum(product, axis=0))


@dataclass
class PeerPlan:
    group: dist.ProcessGroup
    buffers: tuple[
        tuple[Tensor, _SymmetricMemory],
        tuple[Tensor, _SymmetricMemory],
        tuple[Tensor, _SymmetricMemory],
    ]
    pointers: torch.Tensor
    weight_pointers: torch.Tensor
    max_rows: int
    max_width: int
    max_slots: int
    route_pointers: torch.Tensor
    gate_chunk_rows: int | None = None
    gather_stream: torch.cuda.Stream | None = None

    @property
    def route_buffer(self) -> Tensor:
        return self.buffers[2][0]

    def synchronize(self) -> None:
        # The shared signal pad fences all preceding peer accesses on this
        # stream, including writes to the separate score and route buffers.
        self.buffers[0][1].barrier()

    def stage(
        self, rows: Tensor, scores: Tensor | None = None, extra: Tensor | None = None
    ) -> None:
        # Both phases read peer memory asynchronously. The first barrier protects
        # the previous readers; the second publishes the newly written snapshot.
        self.synchronize()
        self.buffers[0][0][: rows.numel()].copy_(rows.reshape(-1))
        if extra is not None:
            start = self.max_rows * rows.size(1)
            self.buffers[0][0][start : start + extra.numel()].copy_(extra.reshape(-1))
        if scores is not None:
            self.buffers[1][0][: scores.numel()].copy_(scores.flatten())
        self.synchronize()


def prepare_peer_plan(
    group: dist.ProcessGroup,
    device: torch.device | str | int,
    *,
    max_rows: int,
    max_width: int,
    max_slots: int,
    max_routes: int,
) -> PeerPlan:
    """Collectively allocate one reusable scratch area per EP rank on NVLink."""
    import torch.distributed._symmetric_memory as symm

    if group is None or min(max_rows, max_width, max_slots, max_routes) <= 0:
        raise ValueError("an EP group and positive buffer capacities are required")
    device = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    symm.set_backend("NCCL")

    def allocate(
        n: int, dtype: torch.dtype
    ) -> tuple[tuple[Tensor, _SymmetricMemory], Tensor]:
        buf = symm.empty(n, dtype=dtype, device=device)
        handle = symm.rendezvous(buf, group.group_name)
        if not all(handle.buffer_ptrs):
            raise RuntimeError("the EP group must share one addressable NVLink fabric")
        return (buf, handle), torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )

    wide, ptrs = allocate(max_rows * max_width, torch.bfloat16)
    scores, wptrs = allocate(max_slots, torch.float32)
    routes, rptrs = allocate(max_routes, torch.int64)
    return PeerPlan(
        group,
        (wide, scores, routes),
        ptrs,
        wptrs,
        max_rows,
        max_width,
        max_slots,
        rptrs,
    )


def _grid(rows: int, width: int) -> tuple[int, int]:
    return (rows, triton.cdiv(width, 512))


def gather_rows(
    x: Tensor,
    shared: Tensor | None,
    source: Tensor,
    topk: int,
    plan: PeerPlan,
    cu: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, GateWaves | None]:
    """Pull published BF16 rows, optionally overlapping each wave with W13."""
    out = x.new_empty(source.numel(), x.size(1))
    low = x.new_empty(source.numel(), shared.size(1) if shared is not None else 0)
    low_offset = plan.max_rows * x.size(1)
    low_ptrs = plan.pointers + 2 * low_offset if shared is not None else None
    width = max(out.size(1), low.size(1))
    block = min(8192 if width >= 4096 else 2048, next_power_of_2(width))

    first = _stage_remote_rows(plan, source, topk, out, low, low_offset)
    rank, peers = plan.group.rank(), plan.group.size()

    def gather(rows: slice, offsets: Tensor | None) -> None:
        _pull[(out[rows].size(0), triton.cdiv(width, block))](
            plan.pointers,
            source,
            out,
            x.size(1),
            topk,
            block,
            low,
            low_offset,
            low.size(1),
            First=first,
            rank=rank,
            EP=peers,
            start=rows.start or 0,
            num_warps=4 if block > 2048 else 2,
        )

    waves = None
    if cu is not None:
        assert plan.gate_chunk_rows is not None and plan.gather_stream is not None
        # Advance this iterator inside the gate projection. Eagerly queuing
        # every pull here lets the producer monopolize SMs before the first GEMM.
        waves = stage_waves(
            cu, source.numel(), plan.gate_chunk_rows, plan.gather_stream, gather
        )
    elif out.size(0):
        gather(slice(None), None)
    return out, low, low_ptrs, waves


def regather_rows(x: Tensor, source: Tensor, *, topk: int, plan: PeerPlan) -> Tensor:
    """Rebuild the gate input for dW from the per-token checkpoint."""
    plan.stage(x)
    return gather_rows(x, None, source, topk, plan, None)[0]


class _DispatchCtx(FunctionCtx[Tensor, Tensor | None]):
    plan: PeerPlan


class _Dispatch(Function):
    @staticmethod
    def forward(
        ctx: _DispatchCtx,
        x: Tensor,
        shared: Tensor | None,
        source: Tensor,
        dest: Tensor,
        plan: PeerPlan,
        cu: Tensor | None,
    ) -> tuple[Tensor, Tensor, GateWaves | None]:
        plan.stage(x, extra=shared)
        out, low, low_ptrs, waves = gather_rows(
            x, shared, source, dest.size(1), plan, cu
        )
        ctx.save_for_backward(dest, low_ptrs)
        ctx.plan = plan
        return out, low, waves

    @staticmethod
    def backward(
        ctx: _DispatchCtx, grad: Tensor, grad_low: Tensor, unused: None
    ) -> tuple[Tensor | None, ...]:
        dest, low_ptrs = ctx.saved_tensors
        plan = ctx.plan
        plan.stage(grad, extra=grad_low if low_ptrs is not None else None)
        outputs = []
        for g, ptrs in ((grad, plan.pointers), (grad_low, low_ptrs)):
            if ptrs is None:
                outputs.append(None)
                continue
            dx = grad.new_empty(dest.size(0), g.size(1))
            if dx.size(0):
                _pull_sum[_grid(*dx.shape)](
                    ptrs,
                    dest,
                    dest,
                    dx,
                    dx,
                    dx.size(1),
                    dest.size(1),
                    False,
                    False,
                    512,
                    num_warps=8,
                )
            outputs.append(dx)
        return *outputs, None, None, None, None


class _CombineCtx(FunctionCtx[Tensor, Tensor, Tensor | None]):
    plan: PeerPlan
    ordered: bool


class _Combine(Function):
    @staticmethod
    def forward(
        ctx: _CombineCtx,
        y: Tensor,
        scores: Tensor,
        source: Tensor,
        dest: Tensor,
        plan: PeerPlan,
        ordered: bool,
    ) -> Tensor:
        ctx.ordered = ordered
        plan.stage(y)
        out = y.new_empty(scores.size(0), y.size(1))
        keep = ctx.needs_input_grad[1]
        saved = y.new_empty(scores.numel(), y.size(1)) if keep else None
        if out.size(0):
            _pull_sum[_grid(*out.shape)](
                plan.pointers,
                dest,
                scores,
                out,
                saved if keep else out,
                y.size(1),
                scores.size(1),
                True,
                keep,
                512,
                ordered,
                enable_fp_fusion=not ordered,
            )
        ctx.save_for_backward(source, scores, saved)
        ctx.plan = plan
        return out

    @staticmethod
    def backward(ctx: _CombineCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        source, scores, saved = ctx.saved_tensors
        plan = ctx.plan
        grad = grad.contiguous()
        plan.stage(grad, scores)
        dy = grad.new_empty(source.numel(), grad.size(1))
        if dy.size(0):
            width = grad.size(1)
            block = min(8192, next_power_of_2(width)) if width >= 4096 else 512
            _pull_weighted_dy[(dy.size(0), triton.cdiv(width, block))](
                plan.pointers,
                plan.weight_pointers,
                source,
                dy,
                grad.size(1),
                scores.size(1),
                block,
            )
        ds = torch.empty_like(scores) if saved is not None else None
        if ds is not None and scores.numel():
            _dots[(scores.numel(),)](
                grad,
                saved,
                ds,
                grad.size(1),
                scores.size(1),
                next_power_of_2(grad.size(1)),
                ctx.ordered,
            )
        return dy, ds, None, None, None, None


def peer_routes(
    placement: Placement, plan: PeerPlan, ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Exchange only route indices. Activations still travel directly over NVLink."""
    from .placement import peer_sources

    if placement.rows > plan.route_buffer.numel() or ids.numel() > plan.max_slots:
        raise ValueError("input exceeds the prepared EP microbatch size")
    dest = placement.published if placement.published is not None else placement.dest
    source = peer_sources(dest, placement.rows, plan.group)
    return source, placement.dest.view_as(ids)


def peer_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    plan: PeerPlan,
    placement: Placement,
    lora: tuple[Tensor, ...] | None,
    local_mlp: Callable[..., Tensor],
    options: dict[str, object],
    checkpoint_routes: bool = False,
    ordered_bf16_sum: bool = False,
    adapter_slots: Tensor | None = None,
) -> Tensor:
    from loom.layers.moe import _project_source

    if x.dtype != torch.bfloat16 or not x.is_cuda or scores.dtype != torch.float32:
        raise ValueError("direct peer gathers require CUDA BF16 states and FP32 scores")
    width = x.size(1) + (2 * lora[0].size(-2) if lora is not None else 0)
    if max(placement.rows, x.size(0)) > plan.max_rows or width > plan.max_width:
        raise ValueError("invalid local geometry for peer routing")
    source, dest = peer_routes(placement, plan, ids)
    ends = placement.ends
    if adapter_slots is not None:
        assert lora is not None
        slots = lora[0].size(0)
        options["adapter_ends"] = ends
        ends = ends[slots - 1 :: slots].contiguous()
    projected = _project_source(x, lora, adapter_slots) if lora is not None else None
    from ...layers.mixed_lora import mixed_mlp
    from .blockscaled import NativeFP4Weight
    from .cute_mlp import routed_mlp

    cu = None
    if (
        local_mlp in (routed_mlp, mixed_mlp)
        and options.get("backend", "cute") == "cute"
        # FP4 waves use the packed transport in NativePeerPlan. A plain
        # PeerPlan with FP4 weights still supports its original BF16 wire.
        and not isinstance(gate_up, NativeFP4Weight)
        and plan.gather_stream is not None
        and plan.gate_chunk_rows is not None
        and source.numel() > plan.gate_chunk_rows
    ):
        cu = torch.nn.functional.pad(ends, (1, 0))
    local_x, shared, waves = _Dispatch.apply(x, projected, source, dest, plan, cu)
    if waves is not None:
        options["gate_waves"] = waves
    if lora is None:
        shared = None

    def combine(outputs: Tensor) -> Tensor:
        return _Combine.apply(
            outputs, scores.contiguous(), source, dest, plan, ordered_bf16_sum
        )

    if checkpoint_routes and options.get("save_preactivation") is not None:
        from .mxfp8_training import MXFP8TrainingWeight

        if isinstance(gate_up, MXFP8TrainingWeight) and ids.size(1) > 1:
            gather = partial(regather_rows, topk=ids.size(1), plan=plan)
            gate_up = gate_up.with_routed_input(x, source, gather)
        # All ranks replay the same collectives, including empty expert owners.
        if down.shape[-1] < down.shape[-2]:
            options["combine"] = combine

    y = local_mlp(
        local_x, ends, gate_up, down, lora=lora, shared_reduced=shared, **options
    )
    return y if "combine" in options else combine(y)
