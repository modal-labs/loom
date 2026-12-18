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

from ...autograd import Function, FunctionCtx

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
    documents: tuple[int, ...],
    size: int,
    rank: int,
    device: torch.device,
    *,
    per_document: bool = True,
) -> ContextExchange:
    """Convert document zigzags into contiguous ranges of each document or the pack."""
    if any(n % (2 * size) or n <= 0 for n in documents):
        raise ValueError("each physical document length must be divisible by 2 × CP")
    if not per_document and len(documents) > 1:
        # Across the entire pack, a contiguous shard can start and end in
        # different documents. Zigzag rows start in global token order.
        ranks = np.arange(size)
        source = np.repeat(
            np.tile(np.concatenate((ranks, ranks[::-1])), len(documents)),
            np.repeat(np.asarray(documents) // (2 * size), 2 * size),
        ).reshape(size, -1)
        dest = np.repeat(ranks, (source == rank).sum(axis=1))
        return _plan(dest, source[rank], size, device)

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


@dataclass(frozen=True)
class _BoundaryRows:
    splits: tuple[int, ...]
    remote: Tensor
    local: Tensor
    padding: Tensor | None


@lru_cache(maxsize=32)
def aligned_context_exchange(
    widths: tuple[int, ...],
    size: int,
    rank: int,
    chunk: int,
    device: torch.device,
) -> tuple[_BoundaryRows, _BoundaryRows, tuple[int, ...]]:
    """Move each document cut to the next whole chunk, exchanging only its edges."""
    width = np.asarray(widths)
    # A short document fills consecutive ranks, leaving trailing ranks empty.
    stride = np.maximum(chunk, width)
    cuts = np.arange(rank, rank + 2)[:, None] * stride
    start, end = np.minimum((cuts + chunk - 1) // chunk * chunk, size * width)
    # An empty shard keeps one zero row so its document still has a state slot.
    local = np.maximum(end - start, 1)

    def offsets(lengths: np.ndarray) -> np.ndarray:
        return np.arange(lengths.sum()) - np.repeat(lengths.cumsum() - lengths, lengths)

    # Original rows move to the rank owning their chunk's first token.
    position = np.repeat(rank * width, width) + offsets(width)
    dst = (position // chunk * chunk) // np.repeat(stride, width)
    src = (np.repeat(start, local) + offsets(local)) // np.repeat(width, local)

    def rows(peers: np.ndarray, other: np.ndarray) -> _BoundaryRows:
        # A peer equal to size denotes a padding row past the document end.
        remote = np.flatnonzero((peers != rank) & (peers < size))
        remote = remote[peers[remote].argsort(kind="stable")]
        splits = np.bincount(peers[remote], minlength=size)
        own = np.zeros_like(peers)
        own[peers == rank] = np.flatnonzero(other == rank)
        padding = np.flatnonzero(peers == size)
        return _BoundaryRows(
            tuple(splits.tolist()),
            torch.from_numpy(remote).to(device, non_blocking=True),
            torch.from_numpy(own).to(device, non_blocking=True),
            torch.from_numpy(padding).to(device, non_blocking=True)
            if len(padding)
            else None,
        )

    return rows(dst, src), rows(src, dst), tuple(local.tolist())


def _move_boundaries(
    src: _BoundaryRows,
    dst: _BoundaryRows,
    group: dist.ProcessGroup,
    inputs: tuple[Tensor, ...],
) -> tuple[Tensor, ...]:
    # Keep full-width tensors separate. Only concatenate the few rows that
    # cross CP boundaries, then populate each local output in scan order.
    rows = [x[0].flatten(1) for x in inputs]
    edges = [x.index_select(0, src.remote) for x in rows]
    wire = torch.cat(edges, -1) if len(edges) > 1 else edges[0]
    received = _exchange(wire, dst.splits, src.splits, group)
    parts = received.split([x.size(1) for x in rows], -1)
    result = []
    for x, edge, original in zip(rows, parts, inputs, strict=True):
        out = x.index_select(0, dst.local)
        if len(dst.remote):
            out.index_copy_(0, dst.remote, edge)
        if dst.padding is not None:
            out.index_fill_(0, dst.padding, 0)
        result.append(out.view(1, -1, *original.shape[2:]))
    return tuple(result)


class _AlignCtx(FunctionCtx):
    src: _BoundaryRows
    dst: _BoundaryRows
    group: dist.ProcessGroup


class AlignBoundaries(Function):
    """The inverse row exchange is the adjoint, with no reductions."""

    @staticmethod
    def forward(
        ctx: _AlignCtx,
        src: _BoundaryRows,
        dst: _BoundaryRows,
        group: dist.ProcessGroup,
        *inputs: Tensor,
    ) -> tuple[Tensor, ...]:
        ctx.src, ctx.dst, ctx.group = src, dst, group
        return _move_boundaries(src, dst, group, inputs)

    @staticmethod
    def backward(
        ctx: _AlignCtx, *grads: Tensor
    ) -> tuple[None, None, None, *tuple[Tensor, ...]]:
        return None, None, None, *_move_boundaries(ctx.dst, ctx.src, ctx.group, grads)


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


class HaloExchange:
    """Left history for [B, T, ...] shards or a single row of packed documents.

    Each packed document gets its own halo. Fused kernels consume these rows
    separately and accumulate the reverse exchange into their private gradient.
    """

    def __init__(
        self,
        shard: ContextShard | None,
        size: int,
        *,
        widths: tuple[int, ...] | None = None,
    ) -> None:
        self.shard = (
            shard if size and shard is not None and shard.group.size() > 1 else None
        )
        self.size = size
        # Flattened rectangular batches supply their own per-row widths.
        self.widths = (
            getattr(shard, "document_widths", ()) if widths is None else widths
        )

    def fetch(self, x: Tensor) -> Tensor | None:
        """Return [documents or batch, size, ...] or None for a local operation."""
        if self.shard is None:
            return None
        if self.widths and torch.is_grad_enabled() and x.is_floating_point():
            return _PackedHalo.apply(ensure_grad_participation(x), self)
        return self._fetch(x)

    def _fetch(self, x: Tensor) -> Tensor:
        shard, size, widths = self.shard, self.size, self.widths
        assert shard is not None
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
        halo = _exchange(
            ensure_grad_participation(wire), recv, send, shard.group
        ).transpose(0, 1)
        missing = size - sum(recv)
        if missing:
            halo = F.pad(halo, (0, 0) * (halo.ndim - 2) + (missing, 0))
        return halo

    def empty_grad(self, x: Tensor) -> Tensor | None:
        """Allocate only the prefix rows written by a fused backward kernel."""
        if self.shard is None:
            return None
        return x.new_empty(len(self.widths) or x.size(0), self.size, *x.shape[2:])

    def add_grad(self, dx: Tensor, dhalo: Tensor | None) -> None:
        """Add prefix gradients to the local input gradient in rank order."""
        shard, size, widths = self.shard, self.size, self.widths
        if shard is None:
            return
        assert dhalo is not None
        if widths:
            group = shard.group
            send, recv, src, dst = _packed_halo_plan(
                widths, size, group.size(), group.rank(), dx.device
            )
            rows = _exchange(
                dhalo.flatten(0, 1).index_select(0, dst), send, recv, group
            )
            # A short shard can feed multiple successors. Add once per peer
            # in rank order, without atomics or a second full-sized dX.
            for indices, values in zip(src.split(send), rows.split(send), strict=True):
                if len(indices):
                    dx[0].index_copy_(
                        0, indices, dx[0].index_select(0, indices) + values
                    )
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

    def indices(self, device: torch.device) -> Tensor | None:
        """Packed token rows after inserting halos. Plain rows use a slice."""
        if not self.widths:
            return None
        return _halo_order(
            self.widths, self.size, device, torch.is_inference_mode_enabled()
        )[1]

    def prepend(self, x: Tensor, *, pad: int = 0) -> Tensor:
        """Insert the left history before each document or batch row."""
        if not self.size:
            return x
        if self.shard is not None and not self.widths and x.is_floating_point():
            return _Window.apply(self, ensure_grad_participation(x))[0]
        halo = self.fetch(x)
        if halo is None:
            halo = x.new_full(
                (len(self.widths) or x.size(0), self.size, *x.shape[2:]), pad
            )
        if not self.widths:
            return torch.cat((halo, x), dim=1)
        rows = torch.cat((x[0], halo.flatten(0, 1)))
        order, _ = _halo_order(
            self.widths, self.size, x.device, torch.is_inference_mode_enabled()
        )
        return rows.index_select(0, order).unsqueeze(0)

    def window_kv(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Exchange both tails together for a contiguous sliding window."""
        assert self.shard is not None and not self.widths
        if not value.requires_grad:
            key = ensure_grad_participation(key)
        return _Window.apply(self, key, value)


def ensure_grad_participation(x: Tensor) -> Tensor:
    """Frozen ranks still owe other ranks a reverse exchange."""
    if torch.is_grad_enabled() and x.is_floating_point() and not x.requires_grad:
        return x.detach().requires_grad_()
    return x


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
    exchange: HaloExchange


class _PackedHalo(Function):
    """Use the same ordered adjoint as the fused kernels for packed inputs."""

    @staticmethod
    def forward(ctx: _PackedHaloCtx, x: Tensor, exchange: HaloExchange) -> Tensor:
        ctx.exchange = exchange
        return exchange._fetch(x)

    @staticmethod
    def backward(ctx: _PackedHaloCtx, grad: Tensor) -> tuple[Tensor, None]:
        dx = grad.new_zeros(1, sum(ctx.exchange.widths), *grad.shape[2:])
        ctx.exchange.add_grad(dx, grad)
        return dx, None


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


class _WindowCtx(FunctionCtx):
    exchange: HaloExchange


class _Window(Function):
    """Contiguous window for either a single latent or a K/V pair."""

    @staticmethod
    def forward(
        ctx: _WindowCtx, exchange: HaloExchange, *xs: Tensor
    ) -> tuple[Tensor, ...]:
        ctx.exchange = exchange
        # Only pack the tails on the wire. A single latent needs no packing.
        if len(xs) == 1:
            (x,) = xs
            return (torch.cat((exchange._fetch(x), x), dim=1),)
        k, v = xs
        n = exchange.size
        tail = torch.cat((k[:, -n:], v[:, -n:]), dim=-1)
        pk, pv = exchange._fetch(tail).split((k.size(-1), v.size(-1)), dim=-1)
        return torch.cat((pk, k), dim=1), torch.cat((pv, v), dim=1)

    @staticmethod
    def backward(ctx: _WindowCtx, *grads: Tensor) -> tuple[None, *tuple[Tensor, ...]]:
        n = ctx.exchange.size
        if len(grads) == 1:
            (grad,) = grads
            local = grad[:, n:].clone()
            ctx.exchange.add_grad(local, grad[:, :n])
            return None, local
        dk, dv = grads
        prefix = torch.cat((dk[:, :n], dv[:, :n]), dim=-1)
        local = torch.cat((dk[:, n:], dv[:, n:]), dim=-1)
        ctx.exchange.add_grad(local, prefix)
        return None, *local.split((dk.size(-1), dv.size(-1)), dim=-1)
