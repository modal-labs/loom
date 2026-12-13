"""Context-parallel exchanges for causal convolutions and attention."""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate, pairwise
from math import prod
from typing import TYPE_CHECKING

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


@lru_cache(maxsize=256)
def _overlaps(
    source: tuple[int, ...], target: tuple[int, ...], rank: int
) -> tuple[int, ...]:
    start = sum(source[:rank])
    end = start + source[rank]
    return tuple(
        max(0, min(end, hi) - max(start, lo))
        for lo, hi in pairwise(accumulate(target, initial=0))
    )


class _RepartitionCtx(FunctionCtx):
    group: dist.ProcessGroup
    send: tuple[int, ...]
    recv: tuple[int, ...]


class Repartition(Function):
    """Move boundaries between contiguous [batch, tokens, ...] shards."""

    @staticmethod
    def forward(
        ctx: _RepartitionCtx,
        x: Tensor,
        source: tuple[int, ...],
        target: tuple[int, ...],
        group: dist.ProcessGroup,
    ) -> Tensor:
        ctx.group = group
        ctx.send = _overlaps(source, target, group.rank())
        ctx.recv = _overlaps(target, source, group.rank())
        wire = x.transpose(0, 1).contiguous()
        return _exchange(wire, ctx.recv, ctx.send, group).transpose(0, 1)

    @staticmethod
    def backward(ctx: _RepartitionCtx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        wire = grad.transpose(0, 1).contiguous()
        dx = _exchange(wire, ctx.send, ctx.recv, ctx.group)
        return dx.transpose(0, 1), None, None, None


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


class _SequenceToHeadsCtx(FunctionCtx):
    lengths: tuple[int, ...]
    group: dist.ProcessGroup
    shapes: tuple[tuple[int, int], ...]
    batch: int
    local: int
    fused: bool


class SequenceToHeads(Function):
    """Exchange all three projections in a single message per peer."""

    @staticmethod
    def forward(
        ctx: _SequenceToHeadsCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        lengths: tuple[int, ...],
        group: dist.ProcessGroup,
    ) -> tuple[Tensor, ...]:
        world, batch, local = len(lengths), q.size(0), q.size(1)
        qkv = (q, k, v)
        shapes = tuple((t.size(2) // world, t.size(3)) for t in qkv)
        widths = tuple(map(prod, shapes))
        ctx.lengths, ctx.group, ctx.shapes = lengths, group, shapes
        ctx.batch, ctx.local = batch, local
        # Triton addresses the head and feature axes as a single channel index.
        ctx.fused = (
            batch == 1
            and q.is_cuda
            and all(t.stride(3) == 1 and t.stride(2) == t.size(3) for t in qkv)
        )
        if ctx.fused:
            from .cp_qkv_layout import copy_qkv

            wire = q.new_empty(world * local, batch, sum(widths))
            copy_qkv(qkv, wire, world, unpack=False)
        else:
            parts = [
                t.reshape(batch, local, world, c).permute(2, 1, 0, 3)
                for t, c in zip(qkv, widths, strict=True)
            ]
            wire = torch.cat(parts, dim=-1).contiguous().flatten(0, 1)
        out = _exchange(wire, lengths, (local,) * world, group)
        parts = out.transpose(0, 1).split(widths, dim=-1)
        return tuple(t.unflatten(-1, sh) for t, sh in zip(parts, shapes, strict=True))

    @staticmethod
    def backward(
        ctx: _SequenceToHeadsCtx, dq: Tensor, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None, None]:
        lengths, shapes = ctx.lengths, ctx.shapes
        world, batch, local = len(lengths), ctx.batch, ctx.local
        parts = [t.flatten(2).transpose(0, 1) for t in (dq, dk, dv)]
        wire = torch.cat(parts, dim=-1).contiguous()
        out = _exchange(wire, (local,) * world, lengths, ctx.group)
        if ctx.fused:
            from .cp_qkv_layout import copy_qkv

            grads = tuple(out.new_empty(batch, local, world * h, d) for h, d in shapes)
            copy_qkv(grads, out, world, unpack=True)
        else:
            parts = out.view(world, local, batch, -1).split(
                tuple(map(prod, shapes)), dim=-1
            )
            grads = tuple(
                t.unflatten(-1, sh).permute(2, 1, 0, 3, 4).flatten(2, 3)
                for t, sh in zip(parts, shapes, strict=True)
            )
        dq, dk, dv = grads
        return dq, dk, dv, None, None


class _HeadsToSequenceCtx(FunctionCtx):
    group: dist.ProcessGroup
    lengths: tuple[int, ...]
    shape: tuple[int, ...]


class HeadsToSequence(Function):
    """Return output heads to token owners and exchange their adjoints."""

    @staticmethod
    def forward(
        ctx: _HeadsToSequenceCtx,
        t: Tensor,
        local: int,
        lengths: tuple[int, ...],
        group: dist.ProcessGroup,
    ) -> Tensor:
        world = len(lengths)
        ctx.group, ctx.lengths, ctx.shape = (
            group,
            lengths,
            (t.size(0), local, world, *t.shape[2:]),
        )
        batch, _, _, heads, dim = ctx.shape
        recv = _exchange(
            t.transpose(0, 1).contiguous(), (local,) * world, lengths, group
        )
        return (
            recv.view(world, local, batch, heads, dim)
            .permute(2, 1, 0, 3, 4)
            .flatten(2, 3)
        )

    @staticmethod
    def backward(
        ctx: _HeadsToSequenceCtx, dt: Tensor
    ) -> tuple[Tensor, None, None, None]:
        _, local, world, _, _ = ctx.shape
        send = dt.reshape(ctx.shape).permute(2, 1, 0, 3, 4).contiguous().flatten(0, 1)
        grad = _exchange(send, ctx.lengths, (local,) * world, ctx.group)
        return grad.transpose(0, 1), None, None, None
