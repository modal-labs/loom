"""Context-parallel exchanges for causal convolutions and attention."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import wait_tensor
from torch.nn import functional as F

from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from loom.parallelism import ContextShard


def _exchange(
    t: Tensor, recv: tuple[int, ...], send: tuple[int, ...], group: dist.ProcessGroup
) -> Tensor:
    # CuTe consumes a device pointer directly. Issue the CUDA-stream wait before
    # exposing any views, without wrapping the result in a lazy tensor subclass.
    out = torch.ops._c10d_functional.all_to_all_single(
        t, list(recv), list(send), group.group_name
    )
    return wait_tensor(out)


@dataclass(frozen=True)
class ContextExchange:
    """Invertible exchange of whole token rows between context layouts."""

    send: tuple[int, ...]
    receive: tuple[int, ...]
    order: Tensor | None
    inverse: Tensor | None
    send_order: Tensor | None = None
    send_inverse: Tensor | None = None

    def move(self, x: Tensor, group: dist.ProcessGroup, *, restore: bool) -> Tensor:
        if x.ndim < 2 or x.size(1) != sum(self.receive if restore else self.send):
            raise ValueError(
                "Expected [batch, local tokens, ...] for CP redistribution"
            )
        # Wire rows are peer-major on both sides. With several independent
        # partitions, even the zigzag side may revisit a destination rank.
        wire = x.transpose(0, 1).contiguous()
        if restore:
            if self.order is not None:
                wire = wire.index_select(0, self.order)
            wire = _exchange(wire, self.send, self.receive, group)
            if self.send_inverse is not None:
                wire = wire.index_select(0, self.send_inverse)
        else:
            if self.send_order is not None:
                wire = wire.index_select(0, self.send_order)
            wire = _exchange(wire, self.receive, self.send, group)
            if self.inverse is not None:
                wire = wire.index_select(0, self.inverse)
        return wire.transpose(0, 1).contiguous()


def _peer_order(
    peers: np.ndarray, device: torch.device
) -> tuple[Tensor | None, Tensor | None]:
    """Group rows by peer, preserving global token order within each transfer."""
    if np.all(peers[:-1] <= peers[1:]):
        return None, None
    order = peers.argsort(kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    maps = torch.from_numpy(np.stack((order, inverse))).to(device, non_blocking=True)
    return maps[0], maps[1]


def _plan(
    dst: np.ndarray, src: np.ndarray, size: int, device: torch.device
) -> ContextExchange:
    send = tuple(np.bincount(dst, minlength=size).tolist())
    receive = tuple(np.bincount(src, minlength=size).tolist())
    return ContextExchange(
        send, receive, *_peer_order(src, device), *_peer_order(dst, device)
    )


@lru_cache(maxsize=16)
def context_exchange(
    documents: tuple[int, ...], size: int, rank: int, device: torch.device
) -> ContextExchange:
    """Redistribute each document from zigzag to contiguous shards."""
    if any(n % (2 * size) or n <= 0 for n in documents):
        raise ValueError("each physical document length must be divisible by 2 × CP")
    # Rank r sends chunks r and 2P-1-r, and receives 2r and 2r+1.
    widths = np.repeat(np.asarray(documents) // (2 * size), 2)

    def owners(pair: tuple[int, int]) -> np.ndarray:
        return np.repeat(np.tile(pair, len(documents)), widths)

    def zigzag(i: int) -> int:
        return min(i, 2 * size - 1 - i)

    return _plan(
        owners((rank // 2, size - 1 - rank // 2)),
        owners((zigzag(2 * rank), zigzag(2 * rank + 1))),
        size,
        device,
    )


@lru_cache(maxsize=32)
def aligned_context_exchange(
    widths: tuple[int, ...],
    size: int,
    rank: int,
    chunk: int,
    device: torch.device,
) -> tuple[ContextExchange, tuple[int, ...]]:
    """Move contiguous document cuts to the next whole chunk.

    Each original shard has `width` tokens per document. A short document
    fills consecutive ranks from rank zero, leaving only trailing ranks empty.
    """
    destinations, sources, local = [], [], []
    for width in widths:
        ends = np.arange(size + 1) * max(chunk, width)
        ends = np.minimum((ends + chunk - 1) // chunk * chunk, size * width)
        start, end = ends[rank : rank + 2]
        rows = rank * width + np.arange(width)
        destinations.append(np.searchsorted(ends[1:], rows, side="right"))
        sources.append(np.arange(start, end) // width)
        local.append(int(end - start))

    plan = _plan(np.concatenate(destinations), np.concatenate(sources), size, device)
    return plan, tuple(local)


class _RedistributeCtx(FunctionCtx):
    plan: ContextExchange
    group: dist.ProcessGroup
    restore: bool


class Redistribute(Function):
    @staticmethod
    def forward(
        ctx: _RedistributeCtx,
        x: Tensor,
        plan: ContextExchange,
        group: dist.ProcessGroup,
        restore: bool,
    ) -> Tensor:
        ctx.plan, ctx.group, ctx.restore = plan, group, restore
        return plan.move(x, group, restore=restore)

    @staticmethod
    def backward(
        ctx: _RedistributeCtx, grad: Tensor
    ) -> tuple[Tensor, None, None, None]:
        return ctx.plan.move(grad, ctx.group, restore=not ctx.restore), None, None, None


@lru_cache(maxsize=128)
def _halo_splits(
    lengths: tuple[int, ...], rank: int, size: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Each peer needs the last `size` columns preceding its shard."""
    offsets = tuple(accumulate(lengths, initial=0))

    def overlap(src: int, dst: int) -> int:
        if src >= dst:
            return 0
        start = max(offsets[src], offsets[dst] - size)
        return max(0, offsets[src + 1] - start)

    ranks = range(len(lengths))
    return tuple(overlap(rank, i) for i in ranks), tuple(
        overlap(i, rank) for i in ranks
    )


def left_halo(
    x: Tensor, size: int, shard: ContextShard | None, widths: tuple[int, ...] = ()
) -> Tensor | None:
    """Exchange the preceding rows of contiguous [B, T, ...] shards."""
    if shard is None or not size or shard.group.size() == 1:
        return None
    if widths:
        group = shard.group
        send, recv, src, dst = _packed_halo_plan(
            widths, size, group.size(), group.rank(), x.device
        )
        wire = _exchange(x[0].index_select(0, src), recv, send, group)
        out = x.new_zeros(len(widths), size, *x.shape[2:])
        out.flatten(0, 1).index_copy_(0, dst, wire)
        return out
    lengths = shard.contiguous_lengths
    send, recv = _halo_splits(lengths, shard.group.rank(), size)
    # Normally only one neighbor needs a tail. Tiny shards can span multiple peers.
    tails = [x[:, -n:] for n in send if n]
    if len(tails) > 1:
        tail = torch.cat(tails, dim=1)
    else:
        tail = tails[0] if tails else x[:, :0]
    wire = tail.transpose(0, 1).contiguous()
    if torch.is_grad_enabled() and not wire.requires_grad:
        # Participate in the reverse exchange even on a rank with frozen inputs.
        wire = wire.detach().requires_grad_()
    halo = _exchange(wire, recv, send, shard.group).transpose(0, 1)
    missing = size - sum(recv)
    if missing:
        halo = F.pad(halo, (0, 0) * (halo.ndim - 2) + (missing, 0))
    return halo


def add_left_halo_grad(
    dx: Tensor, dhalo: Tensor, shard: ContextShard, widths: tuple[int, ...] = ()
) -> None:
    """Add the adjoint of left_halo to a private [B, T, ...] gradient in place."""
    size = dhalo.size(1)
    if size == 0 or shard.group.size() == 1:
        return
    if widths:
        group = shard.group
        send, recv, src, dst = _packed_halo_plan(
            widths, size, group.size(), group.rank(), dx.device
        )
        rows = _exchange(dhalo.flatten(0, 1).index_select(0, dst), send, recv, group)
        # A short shard can feed multiple successors. Add once per peer
        # in rank order, without atomics or a second full-sized dX.
        for indices, values in zip(src.split(send), rows.split(send), strict=True):
            if len(indices):
                dx[0].index_copy_(0, indices, dx[0].index_select(0, indices) + values)
        return
    send, recv = _halo_splits(shard.contiguous_lengths, shard.group.rank(), size)
    wire = dhalo[:, size - sum(recv) :].transpose(0, 1).contiguous()
    tails = _exchange(wire, send, recv, shard.group).transpose(0, 1)
    # Several successors can depend on the same tiny shard. Accumulate in
    # rank order and touch only the tail instead of zero-padding a dense dX.
    offset = 0
    for n in send:
        if n:
            dx[:, -n:].add_(tails[:, offset : offset + n])
            offset += n


@lru_cache(maxsize=64)
def _packed_halo_plan(
    widths: tuple[int, ...], size: int, world: int, rank: int, device: torch.device
) -> tuple[tuple[int, ...], tuple[int, ...], Tensor, Tensor]:
    # A short document may need rows from several predecessors. Compute
    # the intersection of every shard with the receiver's left window.
    local = np.asarray(widths)[:, None]
    ends = local.cumsum(axis=0)
    delay = np.arange(-size, 0)
    send, receive = [], []
    for peer in range(world):
        row = (peer - rank) * local + delay
        send.append((ends - local + row)[(row >= 0) & (row < local)])
        row = (rank - peer) * local + delay
        receive.append(np.flatnonzero((row >= 0) & (row < local)))
    src = torch.from_numpy(np.concatenate(send)).to(device, non_blocking=True)
    dst = torch.from_numpy(np.concatenate(receive)).to(device, non_blocking=True)
    return tuple(map(len, send)), tuple(map(len, receive)), src, dst


class _PackedHaloCtx(FunctionCtx):
    shard: ContextShard
    widths: tuple[int, ...]


class PackedHalo(Function):
    """One CP exchange of left histories for all documents in a packed row."""

    @staticmethod
    def forward(
        ctx: _PackedHaloCtx,
        x: Tensor,
        size: int,
        shard: ContextShard,
        widths: tuple[int, ...],
    ) -> Tensor:
        ctx.shard, ctx.widths = shard, widths
        halo = left_halo(x, size, shard, widths)
        return (
            halo if halo is not None else x.new_zeros(len(widths), size, *x.shape[2:])
        )

    @staticmethod
    def backward(ctx: _PackedHaloCtx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        dx = grad.new_zeros(1, sum(ctx.widths), *grad.shape[2:])
        add_left_halo_grad(dx, grad, ctx.shard, ctx.widths)
        return dx, None, None, None


@lru_cache(maxsize=64)
def _halo_order(
    widths: tuple[int, ...], size: int, device: torch.device, _inference: bool
) -> tuple[Tensor, Tensor]:
    # Concatenated [tokens, histories] -> [history, tokens] for each document.
    index = np.arange(sum(widths))
    tokens = index + size * np.repeat(np.arange(1, len(widths) + 1), widths)
    order = np.empty(sum(widths) + len(widths) * size, dtype=np.int64)
    order[tokens] = index
    starts = np.cumsum((0, *widths[:-1])) + size * np.arange(len(widths))
    history = (starts[:, None] + np.arange(size)).ravel()
    order[history] = sum(widths) + np.arange(len(history))
    return (
        torch.from_numpy(order).to(device, non_blocking=True),
        torch.from_numpy(tokens).to(device, non_blocking=True),
    )


def halo_indices(widths: tuple[int, ...], size: int, device: torch.device) -> Tensor:
    """Indices of all original tokens after inserting per-document halos."""
    return _halo_order(widths, size, device, torch.is_inference_mode_enabled())[1]


def prepend_halos(
    x: Tensor, size: int, shard: ContextShard, widths: tuple[int, ...]
) -> Tensor:
    """Fetch and insert each document's left context without splitting the pack."""
    if torch.is_grad_enabled() and x.is_floating_point() and not x.requires_grad:
        x = x.detach().requires_grad_()
    halo = PackedHalo.apply(x, size, shard, widths)
    rows = torch.cat((x[0], halo.flatten(0, 1)))
    order, _ = _halo_order(widths, size, x.device, torch.is_inference_mode_enabled())
    return rows.index_select(0, order).unsqueeze(0)


class _WindowKVCtx(FunctionCtx):
    shard: ContextShard
    size: int


class WindowKV(Function):
    """Exchange just the K/V prefix needed by a causal sliding window."""

    @staticmethod
    def forward(
        ctx: _WindowKVCtx, k: Tensor, v: Tensor, size: int, shard: ContextShard
    ) -> tuple[Tensor, Tensor]:
        ctx.shard, ctx.size = shard, size
        tail = torch.cat((k[:, -size:], v[:, -size:]), dim=-1)
        prefix = left_halo(tail, size, shard)
        assert prefix is not None
        pk, pv = prefix.split((k.size(-1), v.size(-1)), dim=-1)
        return torch.cat((pk, k), dim=1), torch.cat((pv, v), dim=1)

    @staticmethod
    def backward(
        ctx: _WindowKVCtx, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor, Tensor, None, None]:
        n = ctx.size
        prefix = torch.cat((dk[:, :n], dv[:, :n]), dim=-1)
        local = torch.cat((dk[:, n:], dv[:, n:]), dim=-1)
        add_left_halo_grad(local, prefix, ctx.shard)
        k, v = local.split((dk.size(-1), dv.size(-1)), dim=-1)
        return k, v, None, None
