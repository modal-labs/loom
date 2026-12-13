"""Causal depthwise convolution with frozen taps and optional per-token coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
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
    if Grad is None:
        result = tl.load(X + offset, valid[:, None], 0.0).to(tl.float32)
        position = tl.load(Pos + idx, valid, -1)
    else:
        result = tl.zeros((ROWS, DIM), tl.float32)
        if DDynamic is not None:
            x = _load_rows(X, Halo, row, col, batch, tokens, WIDTH, K)
    for i in tl.static_range(K):
        if Grad is None:
            delay = i
            out_idx = idx
            values = _load_rows(X, Halo, row - i, col, batch, tokens, WIDTH, K)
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
        result += tl.where((position >= delay)[:, None], values * scale, 0.0)
    if Grad is None:
        result *= SCALE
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
