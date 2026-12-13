"""Ulysses transposes and their exact adjoints, without saving activations."""

from __future__ import annotations

from math import prod

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import wait_tensor

from ..autograd import Function, FunctionCtx


def _exchange(
    t: Tensor, recv: tuple[int, ...], send: tuple[int, ...], group: dist.ProcessGroup
) -> Tensor:
    # CuTe consumes a device pointer directly. Issue the CUDA-stream wait before
    # exposing any views, without wrapping the result in a lazy tensor subclass.
    out = torch.ops._c10d_functional.all_to_all_single(
        t, list(recv), list(send), group.group_name
    )
    return wait_tensor(out)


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
