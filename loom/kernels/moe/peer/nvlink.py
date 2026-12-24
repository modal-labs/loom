"""Direct peer gathers for routed MoE on a single peer-addressable NVLink fabric."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ...autograd import Function, FunctionCtx
from ...triton_utils import next_power_of_2
from .pipeline import GateWaves, stage_waves

if TYPE_CHECKING:
    from torch._C._distributed_c10d import _SymmetricMemory

    from loom.layers.moe_config import MoEActivation

    from ..weights.mxfp8_training import MXFP8TrainingWeight
    from .native import NativePeerPlan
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
    # Issue adjacent column panels for the same token. Interleave the
    # partial last panel instead of leaving an entire wave of short reads.
    panel = tl.program_id(0)
    row = (panel // tl.cdiv(W, BLOCK)).to(tl.int64)
    col = (panel % tl.cdiv(W, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    if WEIGHT:
        # Saving expert outputs for backward can change tl.sum's reduction
        # tree. Match the slot order and rounding of the local gather.
        total = tl.full((BLOCK,), 0, tl.float32)
        for i in tl.static_range(K):
            slot = row * K + i
            addr = tl.load(Map + slot)
            base = tl.load(Ptrs + (addr >> 32)).to(tl.pointer_type(tl.bfloat16))
            x = tl.load(base + (addr & 0xFFFFFFFF) * W + col, col < W, 0)
            if SAVE:
                tl.store(Saved + slot * W + col, x, col < W)
            term = x.to(tl.float32) * tl.load(Scores + slot)
            if ORDERED:
                term = term.to(tl.bfloat16).to(tl.float32)
            total += term
            if ORDERED:
                total = total.to(tl.bfloat16).to(tl.float32)
        tl.store(Out + row * W + col, total, col < W)
        return
    slot = row * K + tl.arange(0, next_power_of_2(K))
    valid_route = slot < (row + 1) * K
    addr = tl.load(Map + slot, valid_route, 0)
    bases = tl.load(Ptrs + (addr >> 32))
    offsets = (addr & 0xFFFFFFFF) * W
    rows = bases.to(tl.pointer_type(tl.bfloat16))
    if BLOCK == 2048:
        rows = tl.multiple_of(rows, 8)
    ptrs = rows[:, None] + offsets[:, None] + col[None, :]
    mask = valid_route[:, None] & (col[None, :] < W)
    x = tl.load(ptrs, mask, 0)
    total = tl.sum(x.to(tl.float32), axis=0)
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


def score_gradients(
    grad: Tensor, scores: Tensor, saved: Tensor | None, ordered: bool
) -> Tensor | None:
    """Dot the source gradient with each unweighted expert output in slot order."""
    if saved is None or not scores.numel():
        return None
    ds = torch.empty_like(scores)
    width = grad.size(1)
    _dots[(scores.numel(),)](
        grad, saved, ds, width, scores.size(1), next_power_of_2(width), ordered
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

    def publish_returns(self, lora_rows: Tensor | None) -> None:
        if lora_rows is None:
            self.synchronize()
        else:
            self.stage(lora_rows)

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
        # A direct return already occupies the published buffer. Every rank
        # still joins both barriers, including those with an empty gradient.
        if rows.data_ptr() != self.buffers[0][0].data_ptr():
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


def _grid(rows: int, width: int, block: int = 512) -> tuple[int]:
    return (rows * triton.cdiv(width, block),)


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


def sum_peer_rows(pointers: Tensor, dest: Tensor, width: int) -> Tensor:
    out = torch.empty((dest.size(0), width), device=dest.device, dtype=torch.bfloat16)
    if out.numel():
        # Eight warps load eight BF16s per lane. A full 2048-column tile
        # keeps the reduction over routes local to each thread.
        block = 2048 if width >= 2048 and width % 8 == 0 else 512
        _pull_sum[_grid(*out.shape, block)](
            pointers,
            dest,
            dest,
            out,
            out,
            width,
            dest.size(1),
            False,
            False,
            block,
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
        dx = sum_peer_rows(plan.pointers, dest, grad.size(1))
        dlow = (
            sum_peer_rows(low_ptrs, dest, grad_low.size(1))
            if low_ptrs is not None
            else None
        )
        return dx, dlow, None, None, None, None


class _CombineCtx(FunctionCtx[Tensor, Tensor, Tensor | None]):
    plan: PeerPlan
    ordered: bool
    executor_scores: bool


class _Combine(Function):
    @staticmethod
    def forward(
        ctx: _CombineCtx,
        y: Tensor,
        scores: Tensor,
        source: Tensor,
        dest: Tensor | None,
        plan: PeerPlan,
        ordered: bool,
        executor_scores: bool,
    ) -> Tensor:
        ctx.ordered = ordered
        ctx.plan = plan
        ctx.executor_scores = executor_scores
        if dest is None:
            # Recompute stops at the local W2 rows needed by the score dots.
            ctx.save_for_backward(source, scores, y)
            return y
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
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(source, scores, y if executor_scores else saved)
        return out

    @staticmethod
    def backward(ctx: _CombineCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        source, scores, saved = ctx.saved_tensors
        plan = ctx.plan
        grad = grad.contiguous()
        local = saved if ctx.executor_scores else None
        ds = None
        if local is not None:
            ds = plan.route_buffer.view(torch.float32)[: scores.numel()].view_as(scores)
            ds.zero_()
        plan.stage(grad, scores)
        dy = grad.new_empty(source.numel(), grad.size(1))
        gather_dy(plan, source, scores.size(1), dy, values=local, ordered=ctx.ordered)
        if ds is not None:
            plan.synchronize()
            ds = ds.clone()
        else:
            ds = score_gradients(grad, scores, saved, ctx.ordered)
        return dy, ds, None, None, None, None, None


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
    gate_up: MXFP8TrainingWeight,
    down: MXFP8TrainingWeight,
    *,
    plan: NativePeerPlan,
    placement: Placement,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor | None,
    gate_up_bias: Tensor | None,
    down_bias: Tensor | None,
    ordered_bf16_sum: bool,
    activation: MoEActivation,
) -> Tensor:
    """Run the peer gather path for trainable MXFP8 projections."""
    from loom.layers.mixed_lora import mixed_mlp
    from loom.layers.moe import _project_source

    from ..cute_mlp import routed_mlp

    route = plan.route
    route.gate_chunk_rows = plan.gate_chunk_rows
    route.gather_stream = plan.projection_stream
    if x.dtype != torch.bfloat16 or not x.is_cuda or scores.dtype != torch.float32:
        raise ValueError("direct peer gathers require CUDA BF16 states and FP32 scores")
    projected = _project_source(x, lora, adapter_slots) if lora is not None else None
    width = x.size(1) + (projected.size(1) if projected is not None else 0)
    if max(placement.rows, x.size(0)) > route.max_rows or width > route.max_width:
        raise ValueError("invalid local geometry for peer routing")
    source, dest = peer_routes(placement, route, ids)
    ends = placement.ends
    if adapter_slots is not None:
        assert lora is not None
        slots = lora[0].size(0)
        ends = ends[slots - 1 :: slots].contiguous()

    # Peer plans always use CuTe. Both single and mixed LoRA consume gate waves.
    cu = None
    if plan.gate_chunk_rows is not None and source.numel() > plan.gate_chunk_rows:
        cu = torch.nn.functional.pad(ends, (1, 0))
    checkpoint = plan.checkpoint_routes and plan.save_preactivation is not None
    direct = checkpoint and lora is None
    packed = direct and cu is not None and ids.size(1) > 1 and x.size(1) >= 64
    if checkpoint and ids.size(1) > 1:
        gather = partial(regather_rows, topk=ids.size(1), plan=route)
        gate_up = gate_up.with_routed_input(x, source, gather, dest if packed else None)
        if direct:
            gate_up.peer = route
    if direct and down_bias is None:
        down.peer = route
    if packed:
        # The gate consumes source tokens and pulls packed records itself.
        local_x, shared, waves = x, None, None
    else:
        local_x, shared, waves = _Dispatch.apply(x, projected, source, dest, route, cu)
        if lora is None:
            shared = None

    replay = checkpoint and down.shape[-1] < down.shape[-2]
    destination: Tensor | None = dest

    def combine(outputs: Tensor) -> Tensor:
        return _Combine.apply(
            outputs,
            scores.contiguous(),
            source,
            destination,
            route,
            ordered_bf16_sum,
            replay,
        )

    if adapter_slots is None:
        local_mlp = partial(routed_mlp, lora=lora, shared_reduced=shared)
    else:
        assert lora is not None and shared is not None
        local_mlp = partial(
            mixed_mlp,
            lora=lora,
            shared_reduced=shared,
            adapter_ends=placement.ends,
            backend="cute",
        )
    y = local_mlp(
        local_x,
        ends,
        gate_up,
        down,
        activation=activation,
        save_preactivation=plan.save_preactivation,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        gate_waves=waves,
        combine=combine if replay else None,
    )
    if replay:
        # Only forward needs the return map. Backward replays the projection
        # locally and sends one scalar per route with the existing dY pull.
        destination = None
        return y
    return combine(y)
