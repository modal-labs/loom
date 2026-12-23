"""Causal depthwise convolution with frozen taps and optional per-token coefficients."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from .cp.exchange import HaloExchange

if TYPE_CHECKING:
    from loom.parallelism import ContextShard


@lru_cache(maxsize=32)
def _tiles(
    documents: tuple[int, ...], rows: int, extra: int, device: torch.device
) -> Tensor:
    # A rectangular grid over documents would pad every short document to
    # the longest in the pack. Assign exactly one tile per strip of rows.
    widths = np.array(documents)
    strips = (widths + extra + rows - 1) // rows
    doc = np.repeat(np.arange(len(widths)), strips)
    first = np.arange(len(doc)) - (np.cumsum(strips) - strips)[doc]
    plan = np.stack(
        (doc, (np.cumsum(widths) - widths)[doc], widths[doc], first * rows), 1
    )
    return torch.from_numpy(plan.astype(np.int32)).to(device, non_blocking=True)


@triton.jit
def _bounds(
    tiles: tl.tensor, tokens: tl.tensor, tile: tl.tensor, ROWS: tl.constexpr
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    if tiles is None:
        batch = tl.program_id(1)
        return batch, batch * tokens, tokens, (tile * ROWS).to(tl.int64)
    else:
        p = tiles + 4 * tile
        return (
            tl.load(p),
            tl.load(p + 1).to(tl.int64),
            tl.load(p + 2),
            tl.load(p + 3).to(tl.int64),
        )


@triton.jit
def _load_rows(
    x: tl.tensor,
    halo: tl.tensor,
    row: tl.tensor,
    col: tl.tensor,
    batch: tl.tensor,
    start: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
) -> tl.tensor:
    offset = (start + row)[:, None] * WIDTH + col[None, :]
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
    Tiles: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
) -> None:
    # A backward tile owns source rows, including the left halo. Every
    # (token, head, delay) gradient belongs to exactly one such tile.
    tile = tl.program_id(0)
    head = tile % (WIDTH // DIM)
    col = head * DIM + tl.arange(0, DIM)
    batch, start, tokens, first = _bounds(Tiles, tokens, tile // (WIDTH // DIM), ROWS)
    row = first + tl.arange(0, ROWS)
    if Grad is not None and (DHalo is not None or Dynamic is not None):
        row -= K - 1
    idx = start + row
    valid = (row >= 0) & (row < tokens)
    offset = idx[:, None] * WIDTH + col[None, :]
    result = tl.zeros((ROWS, DIM), tl.float32)
    if Grad is None:
        residual = tl.load(X + offset, valid[:, None], 0.0).to(tl.float32)
        position = tl.load(Pos + idx, valid, -1)
    elif DDynamic is not None:
        x = _load_rows(X, Halo, row, col, batch, start, tokens, WIDTH, K)
    for i in tl.static_range(K):
        if Grad is None:
            # Match Inkling decode's FP32 sum in stored tap order. Static
            # taps start at the oldest token and dynamic taps at the newest.
            delay = K - 1 - i if Dynamic is None else i
            out_idx = idx
            values = _load_rows(
                X, Halo, row - delay, col, batch, start, tokens, WIDTH, K
            )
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
    documents: tuple[int, ...],
) -> None:
    batch, tokens, width = out.shape
    k = weight.size(-1) if dynamic is None else weight.size(0)
    dim = 128 if dynamic is None else width // dynamic.size(2)
    rows = 16 if dynamic is None else 8
    scale = (k + 1 if dynamic is None else 2 * k + 1) ** -0.5
    start = (
        k - 1 if grad is not None and (dhalo is not None or dynamic is not None) else 0
    )
    tiles = _tiles(documents, rows, start, out.device) if documents else None
    strips = len(tiles) if tiles is not None else triton.cdiv(tokens + start, rows)
    grid = ((width // dim) * strips, batch)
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
        tiles,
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
    exchange: HaloExchange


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
        ctx.exchange = HaloExchange(shard, taps - 1)
        halo = ctx.exchange.fetch(x)
        if halo is not None:
            halo = halo.contiguous()
        out = torch.empty_like(x)
        _run(
            positions,
            weight,
            dynamic,
            x,
            halo,
            None,
            out,
            None,
            None,
            ctx.exchange.widths,
        )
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
        dh = ctx.exchange.empty_grad(dx)
        dd = (
            torch.empty_like(dynamic) if dynamic is not None and x is not None else None
        )
        _run(positions, weight, dynamic, x, halo, grad, dx, dh, dd, ctx.exchange.widths)
        ctx.exchange.add_grad(dx, dh)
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
def _qkv_conv(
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
    K_WIDTH: tl.constexpr,
    TAPS: tl.constexpr,
    BACKWARD: tl.constexpr,
    SILU: tl.constexpr,
    GDP_HEADS: tl.constexpr,
    Tiles: tl.tensor,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
) -> None:
    # Each tile owns a strip of channels from one projection. Use the separate
    # Q/K/V pointers in both directions to avoid splitting/copying the wide QKV.
    tile = tl.program_id(0)
    base = tile % (WIDTH // DIM) * DIM
    # Delta products have several keys and values per query.
    is_q, is_v = base < Q_WIDTH, base >= Q_WIDTH + K_WIDTH
    stride = tl.where(is_q, Q_WIDTH, tl.where(is_v, WIDTH - Q_WIDTH - K_WIDTH, K_WIDTH))
    ptr = tl.where(is_q, Q, tl.where(is_v, V, K))
    col = base + tl.arange(0, DIM)
    local = col - tl.where(is_q, 0, tl.where(is_v, Q_WIDTH + K_WIDTH, Q_WIDTH))
    if GDP_HEADS:
        # Checkpoint channels are [head, update, channel]. Write K/V in
        # scan order and read their gradients with the identical mapping.
        UPDATES: tl.constexpr = K_WIDTH // Q_WIDTH
        DK: tl.constexpr = Q_WIDTH // GDP_HEADS
        DV: tl.constexpr = (WIDTH - Q_WIDTH - K_WIDTH) // (GDP_HEADS * UPDATES)
        k_offset = (
            (local // DK % UPDATES) * GDP_HEADS + local // (UPDATES * DK)
        ) * DK + local % DK
        v_offset = (
            (local // DV % UPDATES) * GDP_HEADS + local // (UPDATES * DV)
        ) * DV + local % DV
        local = tl.where(is_q, local, tl.where(is_v, v_offset, k_offset))
    batch, start, count, first = _bounds(Tiles, tokens, tile // (WIDTH // DIM), ROWS)
    if not BACKWARD or Halo is not None:
        first -= TAPS - 1

    # Keep the overlapping windows in registers. In backward each source
    # row contributes to TAPS later outputs.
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
            value = dy
            if SILU:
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
        if Tiles is not None:
            pos = row if Halo is None else row + TAPS - 1
            positions += (tl.where(valid, pos, -1),)
        else:
            positions += (tl.load(Pos + idx, valid, -1),)
        if i >= TAPS - 1:
            acc = tl.full((DIM,), 0.0, tl.float32)
            for j in tl.static_range(TAPS):
                value = samples[i - (TAPS - 1) + j]
                if BACKWARD:
                    visible = positions[i - (TAPS - 1) + j] >= j
                    acc += tl.where(visible, value * weights[TAPS - 1 - j], 0.0)
                else:
                    visible = positions[i] >= TAPS - 1 - j
                    # FLA and SGLang fuse each product, which matters for FP32 taps.
                    acc = tl.fma(tl.where(visible, value, 0.0), weights[j], acc)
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
                if SILU:
                    acc = acc * tl.sigmoid(acc)
                tl.store(ptr + idx * stride + local, acc, valid)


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
    silu: bool,
    gdp_heads: int,
    documents: tuple[int, ...],
) -> None:
    batch, tokens, width = x.shape
    taps = weight.size(-1)
    rows = 8
    dim = 256 if all(t.size(-1) % 256 == 0 for t in (q, k, v)) else 128
    extra = taps - 1 if backward and halo is not None else 0
    tiles = _tiles(documents, rows, extra, x.device) if documents else None
    strips = len(tiles) if tiles is not None else triton.cdiv(tokens + extra, rows)
    grid = ((width // dim) * strips, batch)
    _qkv_conv[grid](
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
        k.size(-1),
        taps,
        backward,
        silu,
        gdp_heads,
        tiles,
        rows,
        dim,
        num_warps=dim // 128,
    )


class _QKVContext(FunctionCtx[Tensor, Tensor, Tensor | None]):
    gdp_heads: int
    exchange: HaloExchange


class QKVConv(Function):
    """Depthwise convolution with frozen taps and optional fused SiLU."""

    @staticmethod
    def forward(
        ctx: _QKVContext,
        x: Tensor,
        positions: Tensor,
        weight: Tensor,
        widths: tuple[int, int, int],
        exchange: HaloExchange,
        silu: bool,
        gdp_heads: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        ctx.gdp_heads = gdp_heads
        ctx.exchange = exchange
        halo = exchange.fetch(x)
        if halo is not None:
            halo = halo.contiguous()
        if not exchange.widths:
            positions = positions.expand(x.shape[:2]).contiguous()
        q, k, v = (x.new_empty(*x.shape[:2], width) for width in widths)
        pre = torch.empty_like(x) if silu and ctx.needs_input_grad[0] else None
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
            silu=silu,
            gdp_heads=gdp_heads,
            documents=exchange.widths,
        )
        ctx.save_for_backward(positions, weight, pre)
        return q, k, v

    @staticmethod
    def backward(
        ctx: _QKVContext, dq: Tensor, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor | None, ...]:
        positions, weight, pre = ctx.saved_tensors
        dx = dq.new_empty(*dq.shape[:2], weight.size(0))
        dh = ctx.exchange.empty_grad(dx)
        _run_qkv(
            dx,
            dh,
            positions,
            weight,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            pre,
            backward=True,
            silu=pre is not None,
            gdp_heads=ctx.gdp_heads,
            documents=ctx.exchange.widths,
        )
        ctx.exchange.add_grad(dx, dh)
        return dx, None, None, None, None, None, None
