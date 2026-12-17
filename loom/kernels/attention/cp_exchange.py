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


@lru_cache(maxsize=16)
def context_exchange(
    documents: tuple[int, ...],
    size: int,
    rank: int,
    device: torch.device,
    *,
    per_document: bool = False,
) -> ContextExchange:
    """Build static row maps for a contiguous split of the pack or each document."""
    if any(n % (2 * size) or n <= 0 for n in documents):
        raise ValueError("each physical document length must be divisible by 2 × CP")
    # Zigzag rank r owns chunk r and its mirror in every document.
    ranks = np.arange(size)
    zigzag = np.concatenate((ranks, ranks[::-1]))
    chunks = np.asarray(documents) // (2 * size)
    if per_document and len(documents) > 1:
        # Contiguous rank r owns chunks 2r and 2r+1 of every document.
        # Each source sends its two chunks to the same pair of destinations.
        widths = np.repeat(chunks, 2)
        destinations = np.repeat(
            np.tile((rank // 2, size - 1 - rank // 2), len(documents)), widths
        )
        sources = zigzag[2 * rank : 2 * rank + 2]
        peers = np.repeat(np.tile(sources, len(documents)), widths)
        send = tuple(np.bincount(destinations, minlength=size).tolist())
        send_order, send_inverse = _peer_order(destinations, device)
    else:
        owners = np.repeat(
            np.tile(zigzag, len(documents)), np.repeat(chunks, 2 * size)
        ).reshape(size, -1)
        send = tuple((owners == rank).sum(axis=1).tolist())
        send_order = send_inverse = None
        peers = owners[rank]
    receive = tuple(np.bincount(peers, minlength=size).tolist())
    order, inverse = _peer_order(peers, device)
    return ContextExchange(send, receive, order, inverse, send_order, send_inverse)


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

    dst, src = np.concatenate(destinations), np.concatenate(sources)
    send = tuple(np.bincount(dst, minlength=size).tolist())
    receive = tuple(np.bincount(src, minlength=size).tolist())
    send_order, send_inverse = _peer_order(dst, device)
    order, inverse = _peer_order(src, device)
    plan = ContextExchange(send, receive, order, inverse, send_order, send_inverse)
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


def left_halo(x: Tensor, size: int, shard: ContextShard | None) -> Tensor | None:
    """Exchange the preceding rows of contiguous [B, T, ...] shards."""
    if shard is None or not size or shard.group.size() == 1:
        return None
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


def add_left_halo_grad(dx: Tensor, dhalo: Tensor, shard: ContextShard) -> None:
    """Add the adjoint of left_halo to a private [B, T, ...] gradient in place."""
    size = dhalo.size(1)
    if size == 0 or shard.group.size() == 1:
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
