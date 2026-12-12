"""Exchange one row per (source token, selected expert-owner rank).

Within each owner a short, masked slot map expands inputs and reduces weighted
expert outputs. The same maps serve the reverse exchanges for dX and dScores.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from loom.kernels.cute_moe import routed_mlp
from loom.layers.moe import _AfterExchange, _Exchange, _plan


@triton.jit
def _sum(
    X,
    Map,
    Weight,
    Out,
    W: tl.constexpr,
    K: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(K):
        idx = tl.load(Map + row * K + j).to(tl.int64)
        val = tl.load(X + idx * W + col, (idx >= 0) & (col < W), 0).to(tl.float32)
        if WEIGHTED:
            val *= tl.load(Weight + idx, idx >= 0, 0)
        total += val
    tl.store(Out + row * W + col, total, col < W)


@triton.jit
def _scale_gather(Dy, Index, Scores, Out, W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    parent = tl.load(Index + row)
    v = tl.load(Dy + parent * W + col, col < W, 0).to(tl.float32)
    tl.store(Out + row * W + col, v * tl.load(Scores + row), col < W)


@triton.jit
def _dot(Dy, Index, X, Out, W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    parent = tl.load(Index + row)
    a = tl.load(Dy + parent * W + col, col < W, 0).to(tl.float32)
    b = tl.load(X + row * W + col, col < W, 0).to(tl.float32)
    tl.store(Out + row, tl.sum(a * b, axis=0))


def _reduce(rows, inverse, weights=None):
    out = rows.new_empty(inverse.size(0), rows.size(1))
    if out.numel():
        _sum[(out.size(0), triton.cdiv(out.size(1), 512))](
            rows,
            inverse,
            rows if weights is None else weights,
            out,
            out.size(1),
            inverse.size(1),
            weights is not None,
            512,
        )
    return out


class _Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, row_idx, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, row_idx)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return _reduce(grad.contiguous(), inverse), None, None


class _Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, row_idx, inverse, weights):
        ctx.save_for_backward(row_idx, x if ctx.needs_input_grad[3] else None, weights)
        return _reduce(x, inverse, weights)

    @staticmethod
    def backward(ctx, grad):
        index, x, weights = ctx.saved_tensors
        grad = grad.contiguous()
        if weights is None:
            return grad.index_select(0, index), None, None, None
        n, h = index.numel(), grad.size(1)
        dx = grad.new_empty(n, h)
        ds = torch.empty_like(weights) if x is not None else None
        if n:
            _scale_gather[(n, triton.cdiv(h, 512))](grad, index, weights, dx, h, 512)
            if ds is not None:
                _dot[(n,)](grad, index, x, ds, h, triton.next_power_of_2(h))
        return dx, None, None, ds


def _offsets(counts):
    return counts.cumsum(0) - counts


def routed_owner(
    x, ids, scores, gate_up, down, *, group, activation, kernel_options, local_mlp=None
):
    t, k = ids.shape
    world = dist.get_world_size(group)
    experts = gate_up.shape[0]
    slots = torch.arange(ids.numel(), device=x.device)
    route = _plan(ids, experts, group)
    owner = ids.flatten() // experts
    source = slots // k
    keys, to_compact = torch.unique(
        owner * t + source, sorted=True, return_inverse=True
    )
    unique_src = keys.remainder(t)
    idx = torch.arange(keys.numel(), device=x.device)

    send = torch.bincount(keys // t, minlength=world)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    send_split, recv_split = torch.stack((send, recv)).cpu().tolist()
    recvu = sum(recv_split)
    first = torch.full_like(keys, ids.numel())
    first.scatter_reduce_(0, to_compact, slots, reduce="amin")
    local_inverse = torch.full_like(ids, -1, dtype=torch.int64)
    local_inverse.flatten().scatter_(0, first, idx)

    # Every expert assignment carries its compact row ID within this peer and
    # position in the source token's original top-k. Communicate only scalars.
    packed = ((to_compact - _offsets(send)[owner]) * k + slots.remainder(k))[
        route.order
    ]
    remote = packed.new_empty(sum(route.receive))
    dist.all_to_all_single(remote, packed, route.receive, route.send, group)
    source_counts = torch.tensor(route.receive, device=x.device)
    per_route_base = _offsets(recv).repeat_interleave(
        source_counts, output_size=remote.numel()
    )
    incoming_index = (remote // k + per_route_base)[route.local_order]
    inverse_pos = incoming_index * k + remote.remainder(k)[route.local_order]
    remote_inverse = torch.full((recvu, k), -1, device=x.device, dtype=torch.int64)
    remote_inverse.flatten().scatter_(
        0, inverse_pos, torch.arange(inverse_pos.numel(), device=x.device)
    )

    send_x = _Expand.apply(x, unique_src, local_inverse)
    incoming = _Exchange.apply(send_x, send_split, recv_split, group, False)
    scalar = _AfterExchange.apply(scores.flatten()[route.order], incoming)
    rs = _Exchange.apply(scalar, route.send, route.receive, group, False)
    local_x = _Expand.apply(incoming, incoming_index, remote_inverse)
    y = (local_mlp or routed_mlp)(
        local_x, route.ends, gate_up, down, activation=activation, **kernel_options
    )
    partial = _Reduce.apply(y, incoming_index, remote_inverse, rs[route.local_order])
    sent_back = _Exchange.apply(partial, recv_split, send_split, group, False)
    return _Reduce.apply(sent_back, unique_src, local_inverse, None)
