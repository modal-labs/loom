"""Direct peer gathers for routed MoE on a single peer-addressable NVLink fabric."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2
from .peer_pipeline import DEFAULT_GATE_CHUNK_ROWS, GateWaves, stage_waves

if TYPE_CHECKING:
    from torch._C._distributed_c10d import _SymmetricMemory

    from .cute_mlp import ExpertBank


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
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = tl.load(Map + row)
    valid = addr >= 0
    addr = tl.maximum(addr, 0)
    base = tl.load(Ptrs + (addr >> 32)).to(tl.pointer_type(tl.bfloat16))
    if LOW:
        # The fused path always starts at the aligned symmetric allocation.
        base = tl.multiple_of(base, 16)
    peer_row = (addr & 0xFFFFFFFF) // K
    x = tl.load(base + peer_row * W + col, valid & (col < W), 0)
    if LOW:
        # Pull the shared LoRA projections with the same peer lookup as X.
        j = tl.program_id(1) * BLOCK + tl.arange(0, min(BLOCK, next_power_of_2(LOW)))
        y = tl.load(base + low_offset + peer_row * LOW + j, valid & (j < LOW), 0)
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
        tuple[Tensor, _SymmetricMemory] | None,
    ]
    pointers: torch.Tensor
    weight_pointers: torch.Tensor
    max_rows: int
    max_width: int
    max_slots: int
    route_pointers: torch.Tensor | None
    barrier_flag: torch.Tensor
    trim_rows: bool = False
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS
    gather_stream: torch.cuda.Stream | None = None
    source_precedes: Tensor | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.route_pointers is not None:
            world, rank = dist.get_world_size(self.group), dist.get_rank(self.group)
            peers = torch.arange(world, device=self.route_pointers.device)
            owner = peers[:, None]
            # Each receiver starts with its own rows, then visits senders cyclically.
            self.source_precedes = (peers - owner) % world < (rank - owner) % world

    @property
    def route_buffer(self) -> Tensor:
        if self.buffers[2] is None:
            raise ValueError("device routing requires a graphable peer plan")
        return self.buffers[2][0]

    def synchronize(self) -> None:
        dist.all_reduce(self.barrier_flag, group=self.group)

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
    max_routes: int | None = None,
    graphable: bool = False,
    gate_chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS,
) -> PeerPlan:
    """Collectively allocate one reusable scratch area per EP rank on NVLink."""
    import torch.distributed._symmetric_memory as symm

    if max_routes is None:
        max_routes = max_rows
    if group is None or min(max_rows, max_width, max_slots, max_routes) <= 0:
        raise ValueError("an EP group and positive buffer capacities are required")
    if gate_chunk_rows is not None and gate_chunk_rows < 1:
        raise ValueError("gate_chunk_rows must be positive or None")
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
    routes, rptrs = allocate(max_routes, torch.int64) if graphable else (None, None)
    return PeerPlan(
        group,
        (wide, scores, routes),
        ptrs,
        wptrs,
        max_rows,
        max_width,
        max_slots,
        rptrs,
        torch.zeros(1, device=device),
        gate_chunk_rows=gate_chunk_rows,
        gather_stream=torch.cuda.Stream(device)
        if gate_chunk_rows is not None
        else None,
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

    def gather(rows: slice, offsets: Tensor | None) -> None:
        _pull[(out[rows].size(0), triton.cdiv(width, block))](
            plan.pointers,
            source[rows],
            out[rows],
            x.size(1),
            topk,
            block,
            low[rows],
            low_offset,
            low.size(1),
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


@triton.jit
def _route_offsets(
    Counts: tl.tensor,
    Starts: tl.tensor,
    Before: tl.tensor,
    Base: tl.tensor,
    LocalEnds: tl.tensor,
    Fits: tl.tensor,
    WORLD: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    CAP: tl.constexpr,
    ALIGN: tl.constexpr,
    N: tl.tensor,
    S_TILE: tl.constexpr,
    E_TILE: tl.constexpr,
    GroupPad: tl.tensor = None,
    SUBGROUPS: tl.constexpr = 1,
    TRIM: tl.constexpr = False,
) -> None:
    owner = tl.program_id(0)
    running_end = tl.full((), 0, tl.int64)
    for e_block in range(tl.cdiv(EXPERTS, E_TILE)):
        expert = e_block * E_TILE + tl.arange(0, E_TILE)
        key = owner * EXPERTS + expert
        total = tl.full((E_TILE,), 0, tl.int64)
        prefix = tl.full((E_TILE,), 0, tl.int64)
        for s_block in range(tl.cdiv(WORLD, S_TILE)):
            src = s_block * S_TILE + tl.arange(0, S_TILE)
            counts = tl.load(
                Counts + src[:, None] * (WORLD * EXPERTS) + key[None, :],
                (src[:, None] < WORLD) & (expert[None, :] < EXPERTS),
                0,
            )
            before = tl.load(Before + owner * WORLD + src, src < WORLD, 0)
            total += tl.sum(counts, 0)
            prefix += tl.sum(tl.where(before[:, None], counts, 0), 0)
        # Pad between experts. Senders within an expert always stay contiguous.
        if GroupPad is None:
            span = tl.cdiv(total, ALIGN) * ALIGN
        else:
            # Keep the base expert aligned. Only its final adapter subgroup
            # owns the padding, so adding adapters doesn't grow the row budget.
            last = (expert % SUBGROUPS == SUBGROUPS - 1) & (expert < EXPERTS)
            span = total + tl.load(GroupPad + key // SUBGROUPS, last, 0)
        end = running_end + tl.cumsum(span, 0)
        start = tl.load(Starts + key, expert < EXPERTS, 0)
        # Adding the index in the sender's sorted keys gives its destination row.
        tl.store(Base + key, end - span + prefix - start, expert < EXPERTS)
        if owner == RANK:
            # An empty owner still participates with one masked row (or
            # one alignment tile). Fixed-size graphs keep the full tail.
            local_end = tl.minimum(end, CAP)
            tail = tl.maximum(local_end, ALIGN) if TRIM else CAP
            local_end = tl.where(expert == EXPERTS - 1, tail, local_end)
            tl.store(LocalEnds + expert, local_end, expert < EXPERTS)
        running_end += tl.sum(span, 0)
    valid_keys = (tl.load(Starts) == 0) & (tl.load(Starts + WORLD * EXPERTS) == N)
    tl.store(Fits + owner, (running_end <= CAP) & valid_keys)


@triton.jit
def _route_slots(
    Keys: tl.tensor,
    Order: tl.tensor,
    Base: tl.tensor,
    Dest: tl.tensor,
    SlotPtrs: tl.tensor,
    RANK: tl.constexpr,
    N: tl.tensor,
    EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(Keys + i, i < N, 0).to(tl.int64)
    slot = tl.load(Order + i, i < N, 0)
    valid = (i < N) & (key >= 0) & (key < WORLD * EXPERTS)
    row = tl.load(Base + key, valid, 0) + i
    owner = key // EXPERTS
    # Keep remote writes in bounds while the async capacity check is pending.
    row = tl.minimum(tl.maximum(row, 0), CAP - 1)
    addr = (owner << 32) + row
    tl.store(Dest + slot, tl.where(valid, addr, 0), i < N)
    ptr = tl.load(SlotPtrs + owner, valid, 0).to(tl.pointer_type(tl.int64))
    tl.store(ptr + row, (RANK * 4294967296) + slot, valid)


def _device_routes(
    ids: Tensor,
    experts: int,
    plan: PeerPlan,
    *,
    row_alignment: int = 1,
    subgroups: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map top-k slots to owner rows, aligning groups of consecutive adapter subgroups."""
    # Scattered returns need metadata for every possible incoming route,
    # even when only the source tokens have a wide staging allocation.
    buffer = plan.route_buffer
    capacity = buffer.numel()
    if row_alignment < 1 or capacity % row_alignment:
        raise ValueError("peer route capacity must be divisible by its row alignment")
    if subgroups < 1 or experts % subgroups:
        raise ValueError("expected a whole number of adapter subgroups per expert")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("peer routes require int32 or int64 expert IDs")
    # Only histograms and source slot IDs cross the fabric in the route planner.
    world, rank = dist.get_world_size(plan.group), dist.get_rank(plan.group)
    keys, order = ids.flatten().sort(stable=True)
    boundary = torch.arange(world * experts + 1, device=ids.device)
    starts = torch.searchsorted(keys, boundary)
    counts = starts.diff()
    gathered = counts.new_empty(world, world * experts)
    dist.all_gather_single(gathered.flatten(), counts, group=plan.group)
    group_pad = None
    if subgroups > 1 and row_alignment > 1:
        totals = gathered.view(world, -1, subgroups).sum((0, 2))
        group_pad = (-totals) % row_alignment
    base = torch.empty_like(counts)
    ends = counts.new_empty(experts, dtype=torch.int32)
    fits = counts.new_empty(world, dtype=torch.bool)
    trim = plan.trim_rows and not torch.cuda.is_current_stream_capturing()
    _route_offsets[(world,)](
        gathered,
        starts,
        plan.source_precedes,
        base,
        ends,
        fits,
        world,
        experts,
        rank,
        capacity,
        row_alignment,
        ids.numel(),
        min(32, next_power_of_2(world)),
        min(128, next_power_of_2(experts)),
        group_pad,
        subgroups,
        trim,
    )
    torch._assert_async(fits.all(), "invalid expert ID or peer route capacity exceeded")
    dest = torch.empty_like(order).view_as(ids)
    plan.synchronize()
    buffer.fill_(-1)
    plan.synchronize()
    if ids.numel():
        _route_slots[(triton.cdiv(ids.numel(), 256),)](
            keys,
            order,
            base,
            dest,
            plan.route_pointers,
            rank,
            ids.numel(),
            experts,
            world,
            capacity,
            256,
        )
    plan.synchronize()
    if trim:
        # Read one scalar per layer to avoid computing the worst-case skew
        # on every owner. Keep the saved routing table private to this call.
        buffer = buffer[: int(ends[-1])]
    return buffer.clone(), dest, ends


def peer_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    plan: PeerPlan,
    lora: tuple[Tensor, ...] | None,
    local_mlp: Callable[..., Tensor],
    options: dict[str, object],
    ordered_bf16_sum: bool = False,
    adapter_slots: Tensor | None = None,
) -> Tensor:
    from loom.layers.moe import _invert, _plan, _project_source

    if x.dtype != torch.bfloat16 or not x.is_cuda or scores.dtype != torch.float32:
        raise ValueError("direct peer gathers require CUDA BF16 states and FP32 scores")
    if plan.route_pointers is not None:
        if plan.max_rows < plan.route_buffer.numel():
            raise ValueError("generic peer routing requires full expert staging")
        width = x.size(1) + (2 * lora[0].size(-2) if lora is not None else 0)
        if (
            ids.numel() > plan.max_slots
            or x.size(0) > plan.max_rows
            or width > plan.max_width
        ):
            raise ValueError("invalid local geometry for fixed-capacity peer routing")
        if adapter_slots is None:
            source, dest, ends = _device_routes(ids, gate_up.shape[0], plan)
        else:
            assert lora is not None
            slots = lora[0].size(0)
            keys = ids.long() * slots + adapter_slots[:, None]
            source, dest, combined = _device_routes(
                keys, gate_up.shape[0] * slots, plan, subgroups=slots
            )
            options["adapter_ends"] = combined
            ends = combined[slots - 1 :: slots].contiguous()
    else:
        if adapter_slots is not None:
            raise ValueError("mixed peer LoRA requires graphable device routes")
        routes = _plan(
            ids,
            gate_up.shape[0],
            plan.group,
            source_start_rank=dist.get_rank(plan.group),
        )
        assert routes.local_order is not None
        nlocal = routes.local_order.numel()
        width = x.size(1) + (2 * lora[0].size(0) if lora is not None else 0)
        # Capacity agreement is collective so a skew on one rank cannot strand peers.
        overflow = torch.tensor(
            int(
                max(nlocal, x.size(0)) > plan.max_rows
                or width > plan.max_width
                or ids.numel() > plan.max_slots
            ),
            device=x.device,
        )
        dist.all_reduce(overflow, op=dist.ReduceOp.MAX, group=plan.group)
        if overflow.item():
            raise ValueError("routing exceeds the prepared peer buffer capacities")
        rank = dist.get_rank(plan.group)

        def exchange(v: Tensor, send: list[int], recv: list[int]) -> Tensor:
            out = v.new_empty(sum(recv))
            dist.all_to_all_single(out, v, recv, send, plan.group)
            return out

        source = exchange(
            routes.order + (rank << 32), routes.send, routes.receive
        ).index_select(0, routes.local_order)
        dest = (
            exchange(
                _invert(routes.local_order) + (rank << 32), routes.receive, routes.send
            )
            .index_select(0, _invert(routes.order))
            .view_as(ids)
        )
        ends = routes.ends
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
    y = local_mlp(
        local_x, ends, gate_up, down, lora=lora, shared_reduced=shared, **options
    )
    return _Combine.apply(y, scores.contiguous(), source, dest, plan, ordered_bf16_sum)
