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


# Direct transfers avoid building an index for small payloads.
_MIN_STAGE_BYTES = 256 << 20


@triton.jit
def _index_rows(
    Source: tl.tensor,
    Rows: tl.tensor,
    n: tl.tensor,
    skip_rank: tl.tensor,
    K: tl.constexpr,
    EP: tl.constexpr,
) -> None:
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    route = tl.load(Source + i, i < n, -1)
    peer = route >> 32
    token = (route & 0xFFFFFFFF) // K
    slot = (route & 0xFFFFFFFF) % K
    include = (route >= 0) & (peer != skip_rank)
    rows = Rows + (token * EP + peer) * (K + 1)
    # Each source slot has a unique destination. The earliest row owns the pull.
    tl.store(rows + 1 + slot, i, include)
    tl.atomic_min(rows, i, include, sem="relaxed")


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
    Rows: tl.tensor = None,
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
    if Rows is not None:
        remote = valid & (peer != rank)
        rows = Rows + (token * EP + peer) * (K + 1)
        if remote & (tl.load(rows) != row):
            return
    base = tl.load(Ptrs + peer).to(tl.pointer_type(tl.bfloat16))
    base = tl.multiple_of(base, 16)
    ptr = base + token * W
    shared = base + low_offset + token * LOW
    x = tl.load(ptr + col, valid & (col < W), 0)
    if LOW:
        j = tl.program_id(1) * BLOCK + tl.arange(0, min(BLOCK, next_power_of_2(LOW)))
        y = tl.load(shared + j, valid & (j < LOW), 0)
        tl.store(Low + row * LOW + j, y, j < LOW)
    tl.store(Out + row * W + col, x, col < W)
    if Rows is not None:
        # The producer processes waves in row order. Fill every later copy
        # from registers before the first consumer can read this token.
        if remote:
            for slot in tl.static_range(K):
                other = tl.load(rows + 1 + slot).to(tl.int64)
                if (other != 0x7FFFFFFF) & (other != row):
                    tl.store(Out + other * W + col, x, col < W)
                    if LOW:
                        tl.store(Low + other * LOW + j, y, j < LOW)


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
def _write_dy(
    Out: tl.tensor,
    Values: tl.tensor,
    ScoreGradPtrs: tl.tensor,
    weights: tl.tensor,
    peer: tl.tensor,
    slot: tl.tensor,
    row: tl.tensor,
    grad: tl.tensor,
    col: tl.tensor,
    W: tl.constexpr,
    ORDERED: tl.constexpr,
) -> None:
    # Only the incoming gradient is shared. Each route has its own score
    # and (when replaying W2) its own unweighted expert output.
    tl.store(Out + row * W + col, grad * tl.load(weights + slot), col < W)
    if Values is not None:
        ds = tl.load(ScoreGradPtrs + peer).to(tl.pointer_type(tl.float32))
        value = tl.load(Values + row * W + col, col < W, 0).to(tl.float32)
        product = grad * value
        if ORDERED:
            product = product.to(tl.bfloat16).to(tl.float32)
        tl.store(ds + slot, tl.sum(product, axis=0))


@triton.jit
def _pull_weighted_dy(
    Ptrs: tl.tensor,
    WeightPtrs: tl.tensor,
    Map: tl.tensor,
    Out: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    Rows: tl.tensor,
    rank: tl.tensor,
    EP: tl.constexpr,
    Values: tl.tensor,
    ScoreGradPtrs: tl.tensor,
    ORDERED: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    addr = tl.load(Map + row)
    if addr < 0:
        tl.store(Out + row * W + col, 0.0, col < W)
        return
    peer = addr >> 32
    slot = addr & 0xFFFFFFFF
    token = slot // K
    if Rows is not None:
        rows = Rows + (token * EP + peer) * (K + 1)
        if (peer != rank) & (tl.load(rows) != row):
            return
    base = tl.load(Ptrs + peer).to(tl.pointer_type(tl.bfloat16))
    base = tl.multiple_of(base, 16)
    weights = tl.load(WeightPtrs + peer).to(tl.pointer_type(tl.float32))
    grad = tl.load(base + token * W + col, col < W, 0).to(tl.float32)
    _write_dy(
        Out, Values, ScoreGradPtrs, weights, peer, slot, row, grad, col, W, ORDERED
    )
    if Rows is not None:
        if peer != rank:
            for j in tl.static_range(K):
                other = tl.load(rows + 1 + j).to(tl.int64)
                if (other != 0x7FFFFFFF) & (other != row):
                    _write_dy(
                        Out,
                        Values,
                        ScoreGradPtrs,
                        weights,
                        peer,
                        token * K + j,
                        other,
                        grad,
                        col,
                        W,
                        ORDERED,
                    )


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
        self,
        rows: Tensor,
        scores: Tensor | None = None,
        extra: Tensor | None = None,
        *,
        combine: Tensor | None = None,
    ) -> None:
        # Both phases read peer memory asynchronously. The first barrier protects
        # the previous readers; the second publishes the newly written snapshot.
        self.synchronize()
        if combine is not None:
            send_partials(combine, rows.contiguous(), self.pointers, self.group.rank())
        else:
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


def _grouped(plan: PeerPlan, count: int, topk: int, width: int) -> bool:
    # Each token has topk return slots. One partial per rank must fit.
    return count * width * 2 > _MIN_STAGE_BYTES and 1 < plan.group.size() <= topk


def group_rows(
    plan: PeerPlan,
    source: Tensor,
    topk: int,
    width: int,
    *,
    combine: bool = False,
) -> Tensor | None:
    """Map (source token, source rank) to the local rows for each route."""
    # Pulls only copy data. Pre-combining dX changes rounding, so its
    # decision must survive padding to a larger CUDA graph bucket.
    count = plan.max_slots if combine else source.numel()
    if not _grouped(plan, count, topk, width):
        return None
    peers = plan.group.size()
    # A peer's last token can be the only one routed here. Size the index
    # by shared source capacity, independent of local load.
    rows = source.new_full(
        (plan.max_slots // topk, peers, topk + 1), 0x7FFFFFFF, dtype=torch.int32
    )
    _index_rows[(triton.cdiv(source.numel(), 256),)](
        source, rows, source.numel(), -1 if combine else plan.group.rank(), topk, peers
    )
    return rows


@triton.jit
def _send_partials(
    Rows: tl.tensor,
    Grad: tl.tensor,
    Return: tl.tensor,
    rank: tl.tensor,
    STRIDE: tl.constexpr,
    EP: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # The token owner receives one BF16 partial per executor. One writer
    # per (token, executor) sums in FP32 with no floating-point atomics.
    i = tl.program_id(0).to(tl.int64)
    rows = Rows + i * (K + 1)
    if tl.load(rows) == 0x7FFFFFFF:
        return
    slot = tl.arange(0, next_power_of_2(K))
    idx = tl.load(rows + slot + 1, slot < K, 0x7FFFFFFF)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptrs = Grad + idx[:, None].to(tl.int64) * W + col[None, :]
    values = tl.load(ptrs, (idx[:, None] != 0x7FFFFFFF) & (col[None, :] < W), 0.0)
    total = tl.sum(values.to(tl.float32), 0)
    token = i // EP
    peer = i % EP
    # Native banks use a contiguous mapping. Other banks use peer pointers.
    if STRIDE:
        base = Return + peer * STRIDE * W
    else:
        base = tl.load(Return + peer).to(tl.pointer_type(tl.bfloat16))
    tl.store(base + (token * EP + rank) * W + col, total, col < W)


@triton.jit
def _receive_partials(
    Dest: tl.tensor,
    Owner: tl.tensor,
    Out: tl.tensor,
    EP: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # Unused slots can contain stale rows from an earlier layer or replay.
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, next_power_of_2(K))
    ranks = tl.load(Dest + token * K + slot, slot < K, -1) >> 32
    peer = tl.arange(0, next_power_of_2(EP))
    valid = tl.max((peer[:, None] == ranks[None, :]).to(tl.int32), 1) != 0
    ptrs = Owner + (token * EP + peer[:, None]) * W + col[None, :]
    values = tl.load(ptrs, valid[:, None] & (col[None, :] < W), 0.0)
    tl.store(Out + token * W + col, tl.sum(values.to(tl.float32), 0), col < W)


def send_partials(
    rows: Tensor, grad: Tensor, target: Tensor, rank: int, stride: int = 0
) -> None:
    tokens, peers, columns = rows.shape
    _send_partials[_grid(tokens * peers, grad.size(1))](
        rows,
        grad,
        target,
        rank,
        stride,
        peers,
        columns - 1,
        grad.size(1),
        512,
        num_warps=8,
    )


def receive_partials(dest: Tensor, owner: Tensor, dx: Tensor, peers: int) -> None:
    if not dx.numel():
        return
    _receive_partials[_grid(*dx.shape)](
        dest, owner, dx, peers, dest.size(1), dx.size(1), 512
    )


def sum_peer_rows(pointers: Tensor, dest: Tensor, width: int) -> Tensor:
    out = torch.empty((dest.size(0), width), device=dest.device, dtype=torch.bfloat16)
    if out.numel():
        _pull_sum[_grid(*out.shape)](
            pointers,
            dest,
            dest,
            out,
            out,
            width,
            dest.size(1),
            False,
            False,
            512,
            num_warps=8,
        )
    return out


def gather_dy(
    plan: PeerPlan,
    source: Tensor,
    topk: int,
    out: Tensor,
    *,
    values: Tensor | None = None,
    ordered: bool = False,
) -> None:
    """Expand dY with per-route weights and optionally compute W2 score gradients."""
    width = out.size(1)
    copies = group_rows(plan, source, topk, width)
    if source.numel():
        _pull_weighted_dy[(source.numel(),)](
            plan.pointers,
            plan.weight_pointers,
            source,
            out,
            width,
            topk,
            next_power_of_2(width),
            copies,
            plan.group.rank(),
            plan.group.size(),
            values,
            plan.route_pointers,
            ordered,
        )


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

    copies = group_rows(plan, source, topk, x.size(1))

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
            Rows=copies,
            rank=plan.group.rank(),
            EP=plan.group.size(),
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


class _DispatchCtx(FunctionCtx[Tensor, Tensor, Tensor | None]):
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
        ctx.save_for_backward(source, dest, low_ptrs)
        ctx.plan = plan
        return out, low, waves

    @staticmethod
    def backward(
        ctx: _DispatchCtx, grad: Tensor, grad_low: Tensor, unused: None
    ) -> tuple[Tensor | None, ...]:
        source, dest, low_ptrs = ctx.saved_tensors
        plan = ctx.plan
        rows = group_rows(plan, source, dest.size(1), grad.size(1), combine=True)
        plan.stage(grad, extra=grad_low if low_ptrs is not None else None, combine=rows)
        if rows is None:
            dx = sum_peer_rows(plan.pointers, dest, grad.size(1))
        else:
            dx = grad.new_empty(dest.size(0), grad.size(1))
            receive_partials(dest, plan.buffers[0][0], dx, plan.group.size())
        dlow = (
            sum_peer_rows(low_ptrs, dest, grad_low.size(1))
            if low_ptrs is not None
            else None
        )
        return dx, dlow, None, None, None, None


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
        gather_dy(plan, source, scores.size(1), dy)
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
