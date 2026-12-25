"""Gather tokens and address return slots across one NVLink fabric."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ...triton_utils import next_power_of_2
from .pipeline import GateWaves, stage_waves

if TYPE_CHECKING:
    from torch._C._distributed_c10d import _SymmetricMemory

    from .placement import Placement


# Direct transfers avoid building an index for small payloads.
_MIN_STAGE_BYTES = 256 << 20


@triton.jit
def _index_remote_rows(
    Source: tl.tensor,
    Rows: tl.tensor,
    n: tl.tensor,
    rank: tl.tensor,
    K: tl.constexpr,
    EP: tl.constexpr,
) -> None:
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    route = tl.load(Source + i, i < n, -1)
    peer = route >> 32
    token = (route & 0xFFFFFFFF) // K
    slot = (route & 0xFFFFFFFF) % K
    remote = (route >= 0) & (peer != rank)
    rows = Rows + (token * EP + peer) * (K + 1)
    # Each source slot has a unique destination. The earliest row owns the pull.
    tl.store(rows + 1 + slot, i, remote)
    tl.atomic_min(rows, i, remote, sem="relaxed")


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
) -> None:
    # Only the incoming gradient is shared. Each route has its own score
    # and (when replaying W2) its own unweighted expert output.
    if Values is not None:
        ds = tl.load(ScoreGradPtrs + peer).to(tl.pointer_type(tl.float32))
        value = tl.load(Values + row * W + col, col < W, 0).to(tl.float32)
        tl.store(ds + slot, tl.sum(grad * value, axis=0))
    # W2 replay can reuse the same row for dY after the score dot reads it.
    tl.store(Out + row * W + col, grad * tl.load(weights + slot), col < W)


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
    _write_dy(Out, Values, ScoreGradPtrs, weights, peer, slot, row, grad, col, W)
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
                    )


@triton.jit
def _dots(
    Dy: tl.tensor,
    Saved: tl.tensor,
    Out: tl.tensor,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    slot = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    a = tl.load(Dy + (slot // K) * W + col, col < W, 0).to(tl.float32)
    b = tl.load(Saved + slot * W + col, col < W, 0).to(tl.float32)
    tl.store(Out + slot, tl.sum(a * b, axis=0))


def score_gradients(
    grad: Tensor, scores: Tensor, saved: Tensor | None
) -> Tensor | None:
    """Dot the source gradient with each unweighted expert output in slot order."""
    if saved is None or not scores.numel():
        return None
    ds = torch.empty_like(scores)
    width = grad.size(1)
    _dots[(scores.numel(),)](
        grad, saved, ds, width, scores.size(1), next_power_of_2(width)
    )
    return ds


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

    def return_rows(self, rows: int, width: int) -> Tensor:
        # The next GEMM writes the outgoing rows in place. Wait for peers
        # still reading this buffer from dispatch or the dW regather.
        self.synchronize()
        return self.buffers[0][0][: rows * width].view(rows, width)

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
) -> PeerPlan:
    """Collectively allocate one reusable scratch area per EP rank on NVLink."""
    import torch.distributed._symmetric_memory as symm

    if group is None or min(max_rows, max_width, max_slots) <= 0:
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
    routes, rptrs = allocate(max_slots, torch.int64)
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


def use_grouped_pulls(plan: PeerPlan, source: Tensor, topk: int, width: int) -> bool:
    # With more ranks than routes, few rows are typically shared.
    return (
        1 < plan.group.size() <= topk and source.numel() * width * 2 > _MIN_STAGE_BYTES
    )


def _group_rows(plan: PeerPlan, source: Tensor, topk: int, width: int) -> Tensor | None:
    """Index remote rows by source token, source rank and top-k slot."""
    if not use_grouped_pulls(plan, source, topk, width):
        return None
    peers = plan.group.size()
    # A peer's last token can be the only one routed here. Size the index
    # by shared source capacity, independent of local load.
    rows = source.new_full(
        (plan.max_slots // topk, peers, topk + 1), 0x7FFFFFFF, dtype=torch.int32
    )
    _index_remote_rows[(triton.cdiv(source.numel(), 256),)](
        source, rows, source.numel(), plan.group.rank(), topk, peers
    )
    return rows


@triton.jit
def _output_addresses(
    Peers: tl.tensor,
    Source: tl.tensor,
    Output: tl.tensor,
    Low: tl.tensor,
    offset: tl.tensor,
    LOW: tl.constexpr,
    L: tl.constexpr,
    M: tl.tensor,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(Source + row, row < M, -1)
    base = tl.load(Peers + (src >> 32), src >= 0, 0)
    addr = base + (src & 0xFFFFFFFF) * (2 * W)
    tl.store(Output + row, tl.where(src >= 0, addr, 0), row < M)
    if LOW:
        # LoRA features share the return barrier and occupy a disjoint tail.
        slot = src & 0xFFFFFFFF
        target = base.to(tl.pointer_type(tl.bfloat16)) + offset + slot * LOW
        col = tl.arange(0, L)
        valid = (src[:, None] >= 0) & (col[None, :] < LOW)
        v = tl.load(Low + row[:, None] * LOW + col[None, :], valid, 0)
        tl.store(target[:, None] + col[None, :], v, valid)


def output_addresses(
    plan: PeerPlan, source: Tensor, width: int, low: Tensor | None = None
) -> Tensor:
    """Map expert rows to their owners' slots and return any narrow LoRA gradients."""
    ptrs = torch.empty_like(source)
    size = low.size(1) if low is not None else 0
    block = 32 if size else 256
    _output_addresses[(triton.cdiv(source.numel(), block),)](
        plan.pointers,
        source,
        ptrs,
        low.contiguous() if low is not None else None,
        plan.max_rows * width if size else 0,
        size,
        next_power_of_2(max(size, 1)),
        source.numel(),
        width,
        block,
    )
    return ptrs


def gather_dy(
    plan: PeerPlan,
    source: Tensor,
    topk: int,
    out: Tensor,
    *,
    values: Tensor | None = None,
) -> None:
    """Expand dY with per-route weights and optionally compute W2 score gradients."""
    width = out.size(1)
    copies = _group_rows(plan, source, topk, width)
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
        )


def gather_replay_gradients(
    plan: PeerPlan, source: Tensor, scores: Tensor, dy: Tensor, values: Tensor
) -> Tensor:
    """Gather weighted dY and return each replayed row's dot to its token owner."""
    gather_dy(plan, source, scores.size(1), dy, values=values)
    plan.synchronize()
    return (
        plan.route_buffer.view(torch.float32)[: scores.numel()].view_as(scores).clone()
    )


def gather_rows(
    x: Tensor,
    shared: Tensor | None,
    source: Tensor,
    topk: int,
    plan: PeerPlan,
    cu: Tensor | None,
) -> tuple[Tensor, Tensor, GateWaves | None]:
    """Pull published BF16 rows, optionally overlapping each wave with W13."""
    out = x.new_empty(source.numel(), x.size(1))
    low = x.new_empty(source.numel(), shared.size(1) if shared is not None else 0)
    low_offset = plan.max_rows * x.size(1)
    width = max(out.size(1), low.size(1))
    block = min(8192 if width >= 4096 else 2048, next_power_of_2(width))

    copies = _group_rows(plan, source, topk, x.size(1))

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
    return out, low, waves


def regather_rows(x: Tensor, source: Tensor, *, topk: int, plan: PeerPlan) -> Tensor:
    """Rebuild the gate input for dW from the per-token checkpoint."""
    plan.stage(x)
    return gather_rows(x, None, source, topk, plan, None)[0]


def peer_routes(
    placement: Placement, plan: PeerPlan, ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Exchange only route indices. Activations still travel directly over NVLink."""
    from .placement import peer_sources

    if max(placement.rows, ids.numel()) > plan.max_slots:
        raise ValueError("input exceeds the prepared EP microbatch size")
    dest = placement.published if placement.published is not None else placement.dest
    source = peer_sources(dest, placement.rows, plan.group)
    return source, placement.dest.view_as(ids)
