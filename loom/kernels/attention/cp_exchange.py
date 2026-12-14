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
    """Permutation between per-document zigzags and contiguous context shards."""

    send: tuple[int, ...]
    receive: tuple[int, ...]
    order: Tensor | None
    inverse: Tensor | None

    def move(self, x: Tensor, group: dist.ProcessGroup, *, restore: bool) -> Tensor:
        if x.ndim < 2 or x.size(1) != sum(self.send):
            raise ValueError(
                "Expected [batch, local tokens, ...] for CP redistribution"
            )
        # Zigzag rows are already in increasing global order. Only the
        # contiguous side of an all-to-all needs a local permutation.
        wire = x.transpose(0, 1).contiguous()
        if restore:
            if self.order is not None:
                wire = wire.index_select(0, self.order)
            wire = _exchange(wire, self.send, self.receive, group)
        else:
            wire = _exchange(wire, self.receive, self.send, group)
            if self.inverse is not None:
                wire = wire.index_select(0, self.inverse)
        return wire.transpose(0, 1).contiguous()


@lru_cache(maxsize=16)
def context_exchange(
    documents: tuple[int, ...], size: int, rank: int, device: torch.device
) -> ContextExchange:
    """Build static row maps once per pack, without device synchronization."""
    if any(n % (2 * size) or n <= 0 for n in documents):
        raise ValueError("each physical document length must be divisible by 2 × CP")
    # Rank r owns chunk r and its mirror in each document. Lay out the
    # owners in global token order, then split at contiguous shard boundaries.
    ranks = np.arange(size)
    owners = np.repeat(
        np.tile(np.concatenate((ranks, ranks[::-1])), len(documents)),
        np.repeat(np.asarray(documents) // (2 * size), 2 * size),
    ).reshape(size, -1)
    send = tuple((owners == rank).sum(axis=1).tolist())
    peers = owners[rank]
    receive = tuple(np.bincount(peers, minlength=size).tolist())
    if np.all(peers[:-1] <= peers[1:]):
        return ContextExchange(send, receive, None, None)
    order = peers.argsort(kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    maps = torch.from_numpy(np.stack((order, inverse))).to(device, non_blocking=True)
    return ContextExchange(send, receive, maps[0], maps[1])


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
