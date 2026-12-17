"""Causal depthwise convolution with frozen taps and optional per-token coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .cp_exchange import add_left_halo_grad, left_halo

if TYPE_CHECKING:
    from loom.parallelism import ContextShard


@triton.jit
def _load_rows(
    x: tl.tensor,
    halo: tl.tensor,
    row: tl.tensor,
    col: tl.tensor,
    batch: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
) -> tl.tensor:
    offset = (batch * tokens + row)[:, None] * WIDTH + col[None, :]
    valid = (row >= 0) & (row < tokens)
    values = tl.load(x + offset, valid[:, None], 0.0)
    if halo is not None:
        index = ((batch + 1) * (K - 1) + row)[:, None] * WIDTH + col[None, :]
        previous = tl.load(halo + index, (row < 0)[:, None], 0.0)
        values = tl.where((row < 0)[:, None], previous, values)
    return values.to(tl.float32)


@triton.jit
def _short_conv(
    X: tl.tensor,
    Halo: tl.tensor,
    Pos: tl.tensor,
    Weight: tl.tensor,
    Dynamic: tl.tensor,
    Grad: tl.tensor,
    Out: tl.tensor,
    DHalo: tl.tensor,
    DDynamic: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
) -> None:
    # A backward tile owns source rows, including the left halo. Every
    # (token, head, delay) gradient belongs to exactly one such tile.
    batch = tl.program_id(1)
    tile = tl.program_id(0)
    head = tile % (WIDTH // DIM)
    col = head * DIM + tl.arange(0, DIM)
    row = (tile // (WIDTH // DIM) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    if Grad is not None and (DHalo is not None or Dynamic is not None):
        row -= K - 1
    idx = batch * tokens + row
    valid = (row >= 0) & (row < tokens)
    offset = idx[:, None] * WIDTH + col[None, :]
    result = tl.zeros((ROWS, DIM), tl.float32)
    if Grad is None:
        residual = tl.load(X + offset, valid[:, None], 0.0).to(tl.float32)
        position = tl.load(Pos + idx, valid, -1)
    elif DDynamic is not None:
        x = _load_rows(X, Halo, row, col, batch, tokens, WIDTH, K)
    for i in tl.static_range(K):
        if Grad is None:
            # Match Inkling decode's FP32 sum in stored tap order. Static
            # taps start at the oldest token and dynamic taps at the newest.
            delay = K - 1 - i if Dynamic is None else i
            out_idx = idx
            values = _load_rows(X, Halo, row - delay, col, batch, tokens, WIDTH, K)
        else:
            delay = K - 1 - i
            out_idx = idx + delay
            inside = (row + delay >= 0) & (row + delay < tokens)
            position = tl.load(Pos + out_idx, inside, -1)
            dy = tl.load(Grad + offset + delay * WIDTH, inside[:, None], 0.0)
            values = dy.to(tl.float32) * SCALE
        if Dynamic is None:
            # Native Conv1d stores the oldest tap first, with contiguous delays.
            scale = tl.load(Weight + col * K + K - 1 - delay).to(tl.float32)[None, :]
        else:
            scale = tl.load(Weight + delay * WIDTH + col).to(tl.float32)[None, :]
            index = (out_idx * (WIDTH // DIM) + head) * K + delay
            coefficient = tl.load(Dynamic + index, position >= delay, 0.0)
            scale = scale + coefficient.to(tl.float32)[:, None]
            if DDynamic is not None:
                dot = tl.sum(values * x, axis=1)
                tl.store(
                    DDynamic + index, tl.where(position >= delay, dot, 0.0), inside
                )
        if Grad is None:
            values = tl.where((position >= delay)[:, None], values, 0.0)
            if Dynamic is not None and i == 0:
                result = values * scale
            else:
                result = tl.fma(values, tl.broadcast_to(scale, (ROWS, DIM)), result)
        else:
            result += tl.where((position >= delay)[:, None], values * scale, 0.0)
    if Grad is None:
        result = (result + residual) * SCALE
    else:
        result += dy.to(tl.float32) * SCALE
        if DHalo is not None:
            index = ((batch + 1) * (K - 1) + row)[:, None] * WIDTH + col[None, :]
            tl.store(DHalo + index, result, (row < 0)[:, None])
    tl.store(Out + offset, result, valid[:, None])


def _run(
    positions: Tensor,
    weight: Tensor,
    dynamic: Tensor | None,
    x: Tensor | None,
    halo: Tensor | None,
    grad: Tensor | None,
    out: Tensor,
    dhalo: Tensor | None,
    ddynamic: Tensor | None,
) -> None:
    batch, tokens, width = out.shape
    k = weight.size(-1) if dynamic is None else weight.size(0)
    dim = 128 if dynamic is None else width // dynamic.size(2)
    rows = 16 if dynamic is None else 8
    scale = (k + 1 if dynamic is None else 2 * k + 1) ** -0.5
    start = (
        k - 1 if grad is not None and (dhalo is not None or dynamic is not None) else 0
    )
    grid = ((width // dim) * triton.cdiv(tokens + start, rows), batch)
    _short_conv[grid](
        x,
        halo,
        positions,
        weight,
        dynamic,
        grad,
        out,
        dhalo,
        ddynamic,
        tokens,
        width,
        k,
        scale,
        rows,
        dim,
        enable_fp_fusion=grad is not None,
    )


class _ConvCtx(
    FunctionCtx[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]
):
    shard: ContextShard | None


class _ShortConv(Function):
    @staticmethod
    def forward(
        ctx: _ConvCtx,
        x: Tensor,
        positions: Tensor,
        weight: Tensor,
        dynamic: Tensor | None,
        shard: ContextShard | None,
    ) -> Tensor:
        taps = weight.size(-1) if dynamic is None else weight.size(0)
        halo = left_halo(x, taps - 1, shard)
        if halo is not None:
            halo = halo.contiguous()
        out = torch.empty_like(x)
        _run(positions, weight, dynamic, x, halo, None, out, None, None)
        ctx.shard = shard if halo is not None else None
        # Only the coefficient gradient needs the original activations.
        save = ctx.needs_input_grad[3]
        ctx.save_for_backward(
            positions, weight, dynamic, x if save else None, halo if save else None
        )
        return out

    @staticmethod
    def backward(ctx: _ConvCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        positions, weight, dynamic, x, halo = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch.empty_like(grad)
        taps = weight.size(-1) if dynamic is None else weight.size(0)
        dh = (
            grad.new_empty((grad.size(0), taps - 1, grad.size(2)))
            if ctx.shard is not None
            else None
        )
        dd = (
            torch.empty_like(dynamic) if dynamic is not None and x is not None else None
        )
        _run(positions, weight, dynamic, x, halo, grad, dx, dh, dd)
        if ctx.shard is not None:
            assert dh is not None
            add_left_halo_grad(dx, dh, ctx.shard)
        return dx, None, None, dd, None


def short_conv(
    x: Tensor,
    positions: Tensor,
    weight: Tensor,
    dynamic: Tensor | None,
    shard: ContextShard | None,
) -> Tensor:
    """Static [C,1,K] or dynamic [K,C] taps plus [B,T,H,K] coefficients."""
    batch, tokens, width = x.shape
    if weight.requires_grad or width % 128:
        raise ValueError(
            "Fused short convolution requires frozen taps and 128-channel tiles"
        )
    if dynamic is None:
        if weight.ndim != 3 or weight.shape[:2] != (width, 1):
            raise ValueError("Expected [channels, 1, taps] convolution weights")
    else:
        if weight.shape != (dynamic.size(-1), width) or dynamic.shape != (
            batch,
            tokens,
            width // 128,
            weight.size(0),
        ):
            raise ValueError("Expected one coefficient per 128-channel head and tap")
        dynamic = dynamic.contiguous()
    if shard is not None and torch.is_grad_enabled() and not x.requires_grad:
        # Even a frozen rank may owe a previous rank a halo gradient.
        x = x.detach().requires_grad_()
    positions = positions.expand(x.shape[:2]).contiguous()
    return _ShortConv.apply(
        x.contiguous(), positions, weight.contiguous(), dynamic, shard
    )


@triton.jit
def _silu_qkv(
    X: tl.tensor,
    Halo: tl.tensor,
    Pos: tl.tensor,
    Weight: tl.tensor,
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Pre: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    Q_WIDTH: tl.constexpr,
    TAPS: tl.constexpr,
    BACKWARD: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
) -> None:
    # Each tile owns a strip of channels from one projection. Use the separate
    # Q/K/V pointers in both directions to avoid splitting/copying the wide QKV.
    batch = tl.program_id(1)
    tile = tl.program_id(0)
    base = tile % (WIDTH // DIM) * DIM
    part = tl.minimum(base // Q_WIDTH, 2)
    stride = tl.where(part == 2, WIDTH - 2 * Q_WIDTH, Q_WIDTH)
    ptr = tl.where(part == 2, V, tl.where(part == 1, K, Q))
    col = base + tl.arange(0, DIM)
    local = col - part * Q_WIDTH
    first = (tile // (WIDTH // DIM) * ROWS).to(tl.int64)
    if not BACKWARD or Halo is not None:
        first -= TAPS - 1

    if DOCUMENTS:
        # Pos contains local cumulative offsets in this layout. The two
        # ranks own equal-sized contiguous halves of each document.
        start = tl.load(Pos + batch).to(tl.int64)
        count = tl.load(Pos + batch + 1) - start
        if first >= count:
            return
    else:
        start = batch * tokens
        count = tokens

    # Keep the overlapping windows in registers. In backward each source
    # row contributes to TAPS later outputs, with one SiLU derivative per row.
    weights = ()
    for i in tl.static_range(TAPS):
        weights += (tl.load(Weight + col * TAPS + i).to(tl.float32),)
    samples = ()
    positions = ()
    for i in tl.static_range(ROWS + TAPS - 1):
        row = first + i
        idx = start + row
        valid = (row >= 0) & (row < count)
        if BACKWARD:
            dy = tl.load(ptr + idx * stride + local, valid, 0.0).to(tl.float32)
            z = tl.load(Pre + idx * WIDTH + col, valid, 0.0).to(tl.float32)
            gate = tl.sigmoid(z)
            value = dy * gate * (1.0 + z * (1.0 - gate))
        else:
            value = tl.load(X + idx * WIDTH + col, valid, 0.0).to(tl.float32)
            if Halo is not None:
                offset = ((batch + 1) * (TAPS - 1) + row) * WIDTH + col
                previous = tl.load(Halo + offset, row < 0, 0.0)
                value = tl.where(row < 0, previous.to(tl.float32), value)
        samples += (value,)
        if DOCUMENTS:
            pos = row if Halo is None else row + count
            positions += (tl.where(valid, pos, -1),)
        else:
            positions += (tl.load(Pos + idx, valid, -1),)
        if i >= TAPS - 1:
            acc = tl.full((DIM,), 0.0, tl.float32)
            for j in tl.static_range(TAPS):
                value = samples[i - (TAPS - 1) + j]
                if BACKWARD:
                    visible = positions[i - (TAPS - 1) + j] >= j
                    term = value * weights[TAPS - 1 - j]
                else:
                    visible = positions[i] >= TAPS - 1 - j
                    term = value * weights[j]
                acc += tl.where(visible, term, 0.0)
            if BACKWARD:
                src = row - (TAPS - 1)
                tl.store(
                    X + (idx - (TAPS - 1)) * WIDTH + col,
                    acc,
                    (src >= 0) & (src < count),
                )
                if Halo is not None:
                    tl.store(
                        Halo + (batch * (TAPS - 1) + row) * WIDTH + col, acc, src < 0
                    )
            else:
                if Pre is not None:
                    tl.store(Pre + idx * WIDTH + col, acc, valid)
                tl.store(ptr + idx * stride + local, acc * tl.sigmoid(acc), valid)


def _run_qkv(
    x: Tensor,
    halo: Tensor | None,
    positions: Tensor,
    weight: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pre: Tensor | None,
    *,
    backward: bool,
    documents: tuple[int, ...] = (),
) -> None:
    batch, tokens, width = x.shape
    taps = weight.size(-1)
    rows = 8
    dim = 256 if q.size(-1) % 256 == v.size(-1) % 256 == 0 else 128
    extra = taps - 1 if backward and halo is not None else 0
    if documents:
        batch, tokens = len(documents), max(documents)
    grid = (triton.cdiv(tokens + extra, rows) * (width // dim), batch)
    _silu_qkv[grid](
        x,
        halo,
        positions,
        weight,
        q,
        k,
        v,
        pre,
        tokens,
        width,
        q.size(-1),
        taps,
        backward,
        bool(documents),
        rows,
        dim,
        num_warps=dim // 128,
    )


class _QKVContext(FunctionCtx[Tensor, Tensor, Tensor | None]):
    shard: ContextShard | None
    documents: tuple[int, ...]


def _document_tails(x: Tensor, size: int, documents: tuple[int, ...]) -> Tensor:
    return torch.cat(
        [
            torch.nn.functional.pad(doc, (0, 0, size - doc.size(1), 0))
            if doc.size(1) < size
            else doc[:, -size:]
            for doc in x.split(documents, 1)
        ]
    )


class QKVConv(Function):
    """Depthwise SiLU convolution with frozen taps and contiguous scan inputs."""

    @staticmethod
    def forward(
        ctx: _QKVContext,
        x: Tensor,
        positions: Tensor,
        weight: Tensor,
        widths: tuple[int, int, int],
        shard: ContextShard | None,
        documents: tuple[int, ...] = (),
    ) -> tuple[Tensor, Tensor, Tensor]:
        ctx.documents = documents
        size = weight.size(-1) - 1
        if documents:
            assert shard is not None and shard.group.size() == 2
            sender = shard.group.rank() == 0
            tails = (
                _document_tails(x, size, documents)
                if sender
                else x.new_empty(len(documents), size, x.size(2))
            )
            dist.broadcast(tails, group=shard.group, group_src=0)
            halo = None if sender else tails
        else:
            halo = left_halo(x, size, shard)
            if halo is not None:
                halo = halo.contiguous()
            positions = positions.expand(x.shape[:2]).contiguous()
        q, k, v = (x.new_empty(*x.shape[:2], width) for width in widths)
        pre = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        _run_qkv(
            x,
            halo,
            positions,
            weight,
            q,
            k,
            v,
            pre,
            backward=False,
            documents=documents,
        )
        ctx.shard = shard if documents or halo is not None else None
        ctx.save_for_backward(positions, weight, pre)
        return q, k, v

    @staticmethod
    def backward(
        ctx: _QKVContext, dq: Tensor, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor | None, ...]:
        positions, weight, pre = ctx.saved_tensors
        assert pre is not None
        dx = torch.empty_like(pre)
        dh = (
            dx.new_empty(
                len(ctx.documents) or dx.size(0), weight.size(-1) - 1, dx.size(2)
            )
            if ctx.shard is not None
            else None
        )
        first = (
            bool(ctx.documents)
            and ctx.shard is not None
            and ctx.shard.group.rank() == 0
        )
        _run_qkv(
            dx,
            None if first else dh,
            positions,
            weight,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            pre,
            backward=True,
            documents=ctx.documents,
        )
        if ctx.documents:
            assert ctx.shard is not None and dh is not None
            dist.broadcast(dh, group=ctx.shard.group, group_src=1)
            if first:
                for doc, tail in zip(
                    dx.split(ctx.documents, 1), dh.unbind(), strict=True
                ):
                    doc[:, -tail.size(0) :].add_(tail[-doc.size(1) :])
        elif ctx.shard is not None:
            assert dh is not None
            add_left_halo_grad(dx, dh, ctx.shard)
        return (dx, None, None, None, None, None)[: len(ctx.needs_input_grad)]
