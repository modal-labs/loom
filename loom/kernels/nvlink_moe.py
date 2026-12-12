"""Direct peer gathers for routed MoE on a single peer-addressable NVLink fabric."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _pull(Ptrs, Map, Out, W: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = tl.load(Map + row)
    valid = addr >= 0
    addr = tl.maximum(addr, 0)
    base = tl.load(Ptrs + (addr >> 32)).to(tl.pointer_type(tl.bfloat16))
    peer_row = (addr & 0xFFFFFFFF) // K
    x = tl.load(base + peer_row * W + col, valid & (col < W), 0)
    tl.store(Out + row * W + col, x, col < W)


@triton.jit
def _pull_sum(
    Ptrs,
    Map,
    Scores,
    Out,
    Saved,
    W: tl.constexpr,
    K: tl.constexpr,
    WEIGHT: tl.constexpr,
    SAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = row * K + tl.arange(0, triton.next_power_of_2(K))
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
    tl.store(Out + row * W + col, tl.sum(values, axis=0), col < W)


@triton.jit
def _pull_weighted_dy(
    Ptrs, WeightPtrs, Map, Out, W: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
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
def _dots(Dy, Saved, Out, W: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    a = tl.load(Dy + (slot // K) * W + col, col < W, 0).to(tl.float32)
    b = tl.load(Saved + slot * W + col, col < W, 0).to(tl.float32)
    tl.store(Out + slot, tl.sum(a * b, axis=0))


@dataclass
class PeerPlan:
    group: object
    buffers: tuple
    pointers: torch.Tensor
    weight_pointers: torch.Tensor
    max_rows: int
    max_width: int
    max_slots: int
    route_pointers: torch.Tensor | None
    barrier_flag: torch.Tensor

    def synchronize(self):
        dist.all_reduce(self.barrier_flag, group=self.group)

    def stage(self, rows, scores=None, extra=None):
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
    group,
    device,
    *,
    max_rows,
    max_width,
    max_slots,
    graphable=False,
):
    """Collectively allocate one reusable scratch area per EP rank on NVLink."""
    import torch.distributed._symmetric_memory as symm

    if group is None or min(max_rows, max_width, max_slots) <= 0:
        raise ValueError("an EP group and positive buffer capacities are required")
    symm.set_backend("NCCL")
    symm.enable_symm_mem_for_group(group.group_name)

    def allocate(n, dtype):
        buf = symm.empty(n, dtype=dtype, device=device)
        handle = symm.rendezvous(buf, group.group_name)
        if not all(handle.buffer_ptrs):
            raise RuntimeError("the EP group must share one addressable NVLink fabric")
        return (buf, handle), torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )

    wide, ptrs = allocate(max_rows * max_width, torch.bfloat16)
    scores, wptrs = allocate(max_slots, torch.float32)
    routes, rptrs = allocate(max_rows, torch.int64) if graphable else (None, None)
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
    )


def _grid(rows, width):
    return (rows, triton.cdiv(width, 512))


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shared, source, dest, plan):
        plan.stage(x, extra=shared)
        out = x.new_empty(source.numel(), x.size(1))
        low = x.new_empty(source.numel(), shared.size(1) if shared is not None else 0)
        low_ptrs = (
            plan.pointers + 2 * plan.max_rows * x.size(1)
            if shared is not None
            else None
        )
        if out.size(0):
            for result, ptrs in ((out, plan.pointers), (low, low_ptrs)):
                if result.size(1):
                    width = result.size(1)
                    block = min(
                        8192 if width >= 4096 else 2048, triton.next_power_of_2(width)
                    )
                    _pull[(result.size(0), triton.cdiv(width, block))](
                        ptrs,
                        source,
                        result,
                        width,
                        dest.size(1),
                        block,
                        num_warps=4 if width >= 4096 else 8,
                    )
        ctx.save_for_backward(dest, low_ptrs)
        ctx.plan = plan
        return out, low

    @staticmethod
    def backward(ctx, grad, grad_low):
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
        return *outputs, None, None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, scores, source, dest, plan):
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
            )
        ctx.save_for_backward(source, scores, saved)
        ctx.plan = plan
        return out

    @staticmethod
    def backward(ctx, grad):
        source, scores, saved = ctx.saved_tensors
        plan = ctx.plan
        grad = grad.contiguous()
        plan.stage(grad, scores)
        dy = grad.new_empty(source.numel(), grad.size(1))
        if dy.size(0):
            width = grad.size(1)
            block = min(8192, triton.next_power_of_2(width)) if width >= 4096 else 512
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
                triton.next_power_of_2(grad.size(1)),
            )
        return dy, ds, None, None, None


@triton.jit
def _publish_slots(
    Map,
    SlotPtrs,
    Rank: tl.constexpr,
    N: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    addr = tl.load(Map + slot, slot < N, 0)
    base = tl.load(SlotPtrs + (addr >> 32)).to(tl.pointer_type(tl.int64))
    row = addr & 0xFFFFFFFF
    tl.store(
        base + row, (Rank * 4294967296) + slot.to(tl.int64), (slot < N) & (row < CAP)
    )


def _device_routes(ids, experts, plan):
    # Only histograms and source slot IDs cross the fabric in the route planner.
    world, rank = dist.get_world_size(plan.group), dist.get_rank(plan.group)
    keys, order = ids.flatten().sort(stable=True)
    boundary = torch.arange(world * experts + 1, device=ids.device)
    starts = torch.searchsorted(keys, boundary)
    counts = starts.diff()
    gathered = counts.new_empty(world, world * experts)
    dist.all_gather_into_tensor(gathered.flatten(), counts, group=plan.group)
    totals = gathered.sum(0).view(world, experts)
    ends = totals.cumsum(1)
    torch._assert_async(
        (ends[:, -1] <= plan.max_rows).all(), "peer route capacity exceeded"
    )
    # Start each receiver at a different source. The ranks then fetch
    # simultaneous row tiles from different owners on the NVLink fabric.
    src = torch.arange(world, device=ids.device)[:, None]
    owner = torch.arange(world * experts, device=ids.device) // experts
    before = (src - owner) % world < (rank - owner) % world
    prefix = (gathered * before).sum(0)
    base = (ends - totals).flatten() + prefix - starts[:-1]
    dest_rows = base.index_select(0, keys) + torch.arange(
        order.numel(), device=ids.device
    )
    # Clamp for address safety in case a device-side capacity assertion fires.
    addresses = ((keys.long() // experts) << 32) + dest_rows.clamp(
        min=0, max=plan.max_rows - 1
    )
    dest = torch.empty_like(addresses).scatter_(0, order, addresses).view_as(ids)
    buffer = plan.buffers[2][0]
    plan.synchronize()
    buffer.fill_(-1)
    plan.synchronize()
    if ids.numel():
        _publish_slots[(triton.cdiv(ids.numel(), 256),)](
            dest, plan.route_pointers, rank, ids.numel(), plan.max_rows, 256
        )
    plan.synchronize()
    source = buffer.clone()
    local_ends = ends[rank].to(torch.int32).clamp_max(plan.max_rows)
    local_ends[-1:].fill_(plan.max_rows)
    return source, dest, local_ends


def peer_moe(x, ids, scores, gate_up, down, *, plan, lora, local_mlp, options):
    from loom.layers.moe import _invert, _plan, _project_source

    if x.dtype != torch.bfloat16 or not x.is_cuda or scores.dtype != torch.float32:
        raise ValueError("direct peer gathers require CUDA BF16 states and FP32 scores")
    if plan.route_pointers is not None:
        width = x.size(1) + (2 * lora[0].size(0) if lora is not None else 0)
        if (
            ids.numel() > plan.max_slots
            or x.size(0) > plan.max_rows
            or width > plan.max_width
        ):
            raise ValueError("invalid local geometry for fixed-capacity peer routing")
        source, dest, ends = _device_routes(ids, gate_up.shape[0], plan)
    else:
        routes = _plan(
            ids,
            gate_up.shape[0],
            plan.group,
            source_start_rank=dist.get_rank(plan.group),
        )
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

        def exchange(v, send, recv):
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
    projected = _project_source(x, lora) if lora is not None else None
    local_x, shared = _Dispatch.apply(x, projected, source, dest, plan)
    if lora is None:
        shared = None
    y = local_mlp(
        local_x, ends, gate_up, down, lora=lora, shared_reduced=shared, **options
    )
    return _Combine.apply(y, scores.contiguous(), source, dest, plan)
