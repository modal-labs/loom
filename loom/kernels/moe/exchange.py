"""Fixed-size process-group communication for balanced expert parallelism.

The ranks agree on the row bound, not on per-peer splits. Sending a feature
stripe to each rank lets that rank perform an arbitrary permutation locally.
A second all-to-all reassembles full rows. For top-k dispatch the first hop
needs only one copy of each token. When a single all-gather is cheaper, use it.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, prod

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ..autograd import Function, FunctionCtx
from .ep_transport import decode_rows, encode_rows
from .expert_mix import ordered_adjoint, ordered_sum
from .routed_gather import gather_sum, route_adjoint
from .routed_rows import CombineRows


def _all_gather(
    x: Tensor, group: dist.ProcessGroup, *, sentinel: bool = False
) -> Tensor:
    out = x.new_empty(x.size(0) * group.size() + sentinel, *x.shape[1:])
    if sentinel:
        out[-1].zero_()
    dist.all_gather_single(out[: x.size(0) * group.size()], x.contiguous(), group=group)
    return out


def _vectors(x: Tensor) -> Tensor:
    # Move aligned stripes in 16-byte vectors. Complex128 is only a
    # bitcast for ATen's memory kernels. No floating point math is involved.
    vector = 16 // x.element_size()
    if (
        x.is_cuda
        and x.is_contiguous()
        and x.size(-1) % vector == 0
        and x.storage_offset() % vector == 0
    ):
        return x.view(torch.complex128)
    return x


def _transpose_stripes(x: Tensor) -> Tensor:
    return _vectors(x).transpose(0, 1).contiguous().view(x.dtype)


def _shard(x: Tensor, rows: int, group: dist.ProcessGroup) -> Tensor:
    """Send each rank a contiguous stripe from every row, plus a local zero row."""
    world = group.size()
    width = prod(x.shape[1:])
    tile = triton.cdiv(width, world)
    data = x.reshape(x.size(0), width)
    if x.size(0) != rows or tile * world != width:
        data = F.pad(data, (0, tile * world - width, 0, rows - x.size(0)))
    wire = _transpose_stripes(data.view(rows, world, tile))
    out = x.new_empty(world * rows + 1, tile)
    out[-1].zero_()
    dist.all_to_all_single(out[:-1].view_as(wire), wire, group=group)
    return out


def _join(striped: Tensor, shape: tuple[int, ...], group: dist.ProcessGroup) -> Tensor:
    world = group.size()
    wire = striped.view(world, -1, striped.size(-1))
    out = torch.empty_like(wire)
    dist.all_to_all_single(out, wire, group=group)
    data = _transpose_stripes(out[:, : shape[0]])
    return data.view(shape[0], data.size(-1) * world)[:, : prod(shape[1:])].reshape(
        shape
    )


@dataclass(frozen=True, slots=True)
class Exchange:
    rows: int
    n: int
    pull: Tensor
    push: Tensor
    group: dist.ProcessGroup

    def dispatch_tokens(self, x: Tensor, k: int, *, compressed: bool = False) -> Tensor:
        """Dispatch [tokens, H] directly, without first expanding the top-k rows."""
        assert x.size(0) * k == self.n
        return _Move.apply(x, self, False, k, compressed)

    def combine(self, x: Tensor, *, compressed: bool = False) -> Tensor:
        """Return [tokens * top_k, H] in original top-k order."""
        assert x.size(0) == self.rows
        return _Move.apply(x, self, True, 1, compressed)

    def _can_reduce(self, x: Tensor, k: int, compressed: bool) -> bool:
        return x.is_cuda and self.rows > 0 and self.rows % k == 0 and not compressed

    def combine_weighted(
        self,
        x: Tensor,
        scores: Tensor,
        *,
        ordered_bf16_sum: bool = False,
        compressed: bool = False,
    ) -> Tensor:
        """Return the top-k sum, reducing the second hop to one row per token."""
        k = scores.size(1)
        if self._can_reduce(x, k, compressed):
            return _Weighted.apply(x.contiguous(), scores, self, ordered_bf16_sum)
        rows = self.combine(x, compressed=compressed)
        order = torch.arange(self.n, device=x.device)
        if ordered_bf16_sum:
            return ordered_sum(rows, scores, order, order)
        return CombineRows.apply(rows, order, order, scores)

    def move(self, x: Tensor, reverse: bool, k: int, compressed: bool) -> Tensor:
        if self.rows == 0:
            return x
        group, rows = self.group, self.rows
        data = encode_rows(x) if compressed else x
        indices = self.push if reverse else self.pull
        n = self.n if reverse else rows
        capacity = triton.cdiv(rows, k)
        if k > 1:
            # Padded slots map to the shared zero row at world * capacity.
            indices = (
                indices // k
                if rows % k == 0
                else (indices // rows) * capacity + (indices % rows) // k
            )
        if group.size() <= max(2, k):
            # For EP2 this is one remote copy, even with no fan-out.
            flat = data.reshape(data.size(0), prod(data.shape[1:]))
            if flat.size(0) != capacity:
                flat = F.pad(flat, (0, 0, 0, capacity - flat.size(0)))
            offset = group.rank() * rows
            src = _all_gather(flat, group, sentinel=True)
            out = src.index_select(0, indices[offset : offset + n]).view(
                n, *data.shape[1:]
            )
        else:
            src = _shard(data, capacity, group)
            send = src.index_select(0, indices)
            del src
            out = _join(send, (n, *data.shape[1:]), group)
        return decode_rows(out, x.size(1), x.dtype) if compressed else out

    def sum_slots(
        self,
        grad: Tensor,
        k: int,
        compressed: bool,
        scores: Tensor | None = None,
        ordered: bool = False,
    ) -> Tensor:
        if self._can_reduce(grad, k, compressed):
            # EP2 has all rows locally after one hop. Otherwise sum the
            # top-k slots on feature owners before the second hop.
            if self.group.size() == 2:
                src = _all_gather(grad, self.group, sentinel=True)
                offset = self.group.rank() * self.rows
                indices = self.push[offset : offset + self.n]
                if scores is not None:
                    scores = scores[offset // k : (offset + self.n) // k]
            else:
                src = _shard(grad, self.rows, self.group)
                indices = self.push
            if ordered:
                assert scores is not None
                summed = ordered_sum(src, scores, self.pull, indices)
            else:
                summed = gather_sum(src, indices, k, scores)
            del src
            if self.group.size() == 2:
                return summed
            return _join(summed, (self.n // k, *grad.shape[1:]), self.group)
        dx = self.move(grad, True, 1, compressed)
        if grad.is_cuda:
            return gather_sum(dx, torch.arange(self.n, device=grad.device), k)
        return (
            dx.view(self.n // k, k, *dx.shape[1:])
            .sum(1, dtype=torch.float32)
            .to(dx.dtype)
        )


class _WeightedCtx(FunctionCtx[Tensor, Tensor]):
    plan: Exchange
    k: int
    ordered: bool


class _Weighted(Function):
    @staticmethod
    def forward(
        ctx: _WeightedCtx, x: Tensor, scores: Tensor, plan: Exchange, ordered: bool
    ) -> Tensor:
        ctx.plan, ctx.k, ctx.ordered = plan, scores.size(1), ordered
        # Each relay needs the scalar weights for all tokens. Each executor
        # saves only its own weights and the exact local values for dScores.
        padded = F.pad(scores.flatten(), (0, plan.rows - plan.n))
        weights = _all_gather(padded, plan.group, sentinel=True)
        off = plan.group.rank() * plan.rows
        local = weights.index_select(0, plan.pull[off : off + plan.rows])
        ctx.save_for_backward(x, local)
        return plan.sum_slots(x, ctx.k, False, weights[:-1].view(-1, ctx.k), ordered)

    @staticmethod
    def backward(ctx: _WeightedCtx, grad: Tensor) -> tuple[Tensor, Tensor, None, None]:
        plan = ctx.plan
        x, scores = ctx.saved_tensors
        # Each executor owns full rows, so dScores uses the same reduction
        # order as the ordinary non-distributed combine, including BF16 dots.
        dy = plan.move(grad, False, ctx.k, False)
        order = torch.arange(plan.rows, device=x.device)
        adjoint = ordered_adjoint if ctx.ordered else route_adjoint
        dx, ds = adjoint(dy, x, order, scores[:, None])
        off = plan.group.rank() * plan.rows
        dots = _all_gather(ds.flatten(), plan.group, sentinel=True)
        grad_scores = dots.index_select(0, plan.push[off : off + plan.n])
        return dx, grad_scores.view(-1, ctx.k), None, None


class _MoveCtx(FunctionCtx):
    plan: Exchange
    reverse: bool
    k: int
    compressed: bool


class _Move(Function):
    @staticmethod
    def forward(
        ctx: _MoveCtx,
        x: Tensor,
        plan: Exchange,
        reverse: bool,
        k: int,
        compressed: bool,
    ) -> Tensor:
        ctx.plan, ctx.reverse, ctx.k, ctx.compressed = plan, reverse, k, compressed
        return plan.move(x, reverse, k, compressed)

    @staticmethod
    def backward(ctx: _MoveCtx, dy: Tensor) -> tuple[Tensor, None, None, None, None]:
        dx = (
            ctx.plan.sum_slots(dy, ctx.k, ctx.compressed)
            if ctx.k > 1
            else ctx.plan.move(dy, not ctx.reverse, 1, ctx.compressed)
        )
        return dx, None, None, None, None


@triton.jit
def _peer_sources(
    Dest: tl.tensor,
    Source: tl.tensor,
    rows: tl.tensor,
    rank: tl.tensor,
    total: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(Dest + i, i < total, -1)
    src = ((i // rows).to(tl.int64) << 32) | (i % rows)
    tl.store(Source + (d & 0xFFFFFFFF), src, (d >> 32) == rank)


def peer_sources(dest: Tensor, rows: int, group: dist.ProcessGroup) -> Tensor:
    """Invert the packed (executor, row) destinations on their owning rank.

    A captured peer write followed by a flag reduction can expose an incomplete
    table on Hopper. Gather the indices themselves so the local inverse depends
    directly on the collective that delivers every sender's entries.
    """
    source = dest.new_full((rows,), -1)
    if rows:
        if dest.numel() < rows:
            dest = F.pad(dest, (0, rows - dest.numel()), value=-1)
        routes = _all_gather(dest, group)
        total = routes.numel()
        _peer_sources[(triton.cdiv(total, 256),)](
            routes, source, rows, group.rank(), total, 256
        )
    return source


@triton.jit
def _invert(
    push: tl.tensor, pull: tl.tensor, n: tl.tensor, BLOCK: tl.constexpr
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.load(push + i, i < n, n)
    tl.store(pull + j, i, j < n)


def make_exchange(dest: Tensor, rows: int, group: dist.ProcessGroup) -> Exchange:
    """dest[i] = (executor << 32) | padded_row. Entries are globally unique."""
    assert dest.dtype == torch.int64 and dest.ndim == 1 and dest.numel() <= rows
    total = rows * group.size()
    assert total < 2**31
    slots = (dest >> 32) * rows + (dest & 0xFFFFFFFF)
    wire = torch.where(dest < 0, total, slots).int()
    if rows != dest.numel():
        wire = F.pad(wire, (0, rows - dest.numel()), value=total)
    push = _all_gather(wire, group) if total else wire
    pull = torch.full_like(push, total)
    if total and dest.is_cuda:
        _invert[(triton.cdiv(total, 256),)](push, pull, total, 256)
    elif total:
        valid = push < total
        pull[push[valid].long()] = torch.arange(total, dtype=pull.dtype)[valid]
    return Exchange(rows, dest.numel(), pull, push, group)


@triton.jit
def _relay_rows(
    grad: tl.tensor,
    owners: tl.tensor,
    out: tl.tensor,
    ADJOINT: tl.constexpr,
    WORLD: tl.constexpr,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    owner = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if ADJOINT:
        start = (owner // SLOTS * 2 * SLOTS + owner % SLOTS).to(tl.int64)
        acc = tl.load(grad + start * WIDTH + i, i < WIDTH, 0).to(tl.float32)
        # Every expert's guest slot has the same local index as its home.
        for peer in tl.range(WORLD):
            if tl.load(owners + peer * SLOTS + owner % SLOTS) == owner:
                guest = ((peer * 2 + 1) * SLOTS + owner % SLOTS).to(tl.int64)
                acc += tl.load(grad + guest * WIDTH + i, i < WIDTH, 0).to(tl.float32)
    else:
        row = tl.load(owners + owner).to(tl.int64)
        acc = tl.load(grad + row * WIDTH + i, (row >= 0) & (i < WIDTH), 0)
    tl.store(out + owner.to(tl.int64) * WIDTH + i, acc, i < WIDTH)


class _ReplicaCtx(FunctionCtx[Tensor]):
    group: dist.ProcessGroup


def _relay(
    x: Tensor, ids: Tensor, group: dist.ProcessGroup, *, adjoint: bool
) -> Tensor:
    """Relay the same contiguous expert slice for all ranks without transposes.

    The guest for slot i is always borrowed from slot i on a donor. Each
    relay therefore serves its own strip of the bank with two equal exchanges.
    In backward carry home gradients too, so those terms are summed first.
    """
    world, h = ids.shape
    if world == 2:
        # One contiguous transfer directly between peers. No self traffic.
        here, peer = group.rank(), 1 - group.rank()
        src = x[h:] if adjoint else x
        other = ids[peer if adjoint else here]
        out = x.new_empty(h if adjoint else 2 * h, *x.shape[1:])
        recv = out[-h:]
        splits = [0, h] if here == 0 else [h, 0]
        dist.all_to_all_single(recv, src.contiguous(), splits, splits, group=group)
        _vectors(recv.view(h, -1)).masked_fill_(other[:, None] < 0, 0)
        if adjoint:
            recv.add_(x[:h])
        else:
            out[:h].copy_(x)
        return out
    # Divide each expert only as far as needed for equal splits.
    pieces = world // gcd(world, h)
    slots = h * pieces // world
    width = prod(x.shape[1:])
    banks = 2 if adjoint else 1
    data = x.reshape(banks, h, width)
    if width % pieces:
        data = F.pad(data, (0, -width % pieces))
    wire = data.view(banks, world, slots, -1).transpose(0, 1).contiguous()
    buf = torch.empty_like(wire)
    dist.all_to_all_single(buf, wire, group=group)
    j = torch.arange(slots, device=x.device)
    owners = (
        ids.index_select(1, (group.rank() * slots + j) // pieces) // h
    ) * slots + j
    if x.is_cuda:
        tile = wire.size(-1)
        send = x.new_empty(world, slots, tile)
        _relay_rows[(triton.cdiv(tile, 1024), world * slots)](
            buf, owners, send, adjoint, world, slots, tile, 1024
        )
    elif adjoint:
        acc = buf[:, 0].float().contiguous().view(world * slots, -1)
        for remote, values in zip(owners, buf[:, 1], strict=True):
            active = remote >= 0
            acc[remote[active]] += values[active].float()
        send = acc.to(x.dtype)
    else:
        send = buf.view(world * slots, -1).index_select(
            0, owners.flatten().clamp_min(0)
        )
        send.masked_fill_(owners.view(-1, 1) < 0, 0)
    del buf
    out = x.new_empty(h if adjoint else 2 * h, *x.shape[1:])
    target = out[-h:]
    if not adjoint:
        out[:h].copy_(x)
    recv = (
        target.view_as(send)
        if target.numel() == send.numel()
        else torch.empty_like(send)
    )
    dist.all_to_all_single(recv, send, group=group)
    if width % pieces:
        target.view(h, width).copy_(recv.view(h, -1)[:, :width])
    return out


class _Replicas(Function):
    @staticmethod
    def forward(
        ctx: _ReplicaCtx, x: Tensor, ids: Tensor, group: dist.ProcessGroup
    ) -> Tensor:
        ctx.group = group
        ctx.save_for_backward(ids)
        return _relay(x, ids, group, adjoint=False)

    @staticmethod
    def backward(ctx: _ReplicaCtx, dy: Tensor) -> tuple[Tensor, None, None]:
        (ids,) = ctx.saved_tensors
        return _relay(dy, ids, ctx.group, adjoint=True), None, None


def replicas(x: Tensor, replica_ids: Tensor, group: dist.ProcessGroup) -> Tensor:
    """Append the guest bank, returning summed gradients to home experts."""
    assert replica_ids.shape == (group.size(), x.size(0))
    if x.element_size() == 1 and x.dtype != torch.uint8:
        return _Replicas.apply(
            x.contiguous().view(torch.uint8), replica_ids, group
        ).view(x.dtype)
    return _Replicas.apply(x.contiguous(), replica_ids, group)
