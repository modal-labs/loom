"""Attention over normalized residual blocks with frozen per-layer queries."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _residual_attention(
    blocks: tl.tuple,
    queries: tl.tensor,
    output: tl.tensor,
    stats: tl.tensor,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    # One CTA per token and query. Fold several column tiles into each
    # reduction so a non-power-of-two width wastes at most one partial tile.
    # Multiple heads over a long sequence can exceed signed int32 offsets.
    token, head = tl.program_id(0).to(tl.int64), tl.program_id(1)
    row = head * tl.num_programs(0) + token
    col = tl.arange(0, TILE)
    stats += row * (2 * len(blocks) + 1)
    q = ()
    acc = ()
    for j in tl.static_range(tl.cdiv(WIDTH, TILE)):
        c = col + j * TILE
        q += (tl.load(queries + head * WIDTH + c, c < WIDTH, 0.0) * (WIDTH**-0.5),)
        acc += (tl.full((TILE,), 0.0, tl.float32),)
    peak = -float("inf")
    den = 0.0
    for i in tl.static_range(len(blocks)):
        # RMS scaling commutes with both the dot and the weighted sum.
        sq = tl.zeros((TILE,), tl.float32)
        dot = tl.zeros((TILE,), tl.float32)
        x = ()
        for j in tl.static_range(tl.cdiv(WIDTH, TILE)):
            c = col + j * TILE
            part = tl.load(blocks[i] + token * WIDTH + c, c < WIDTH, 0.0).to(tl.float32)
            x += (part,)
            sq += part * part
            dot += part * q[j]
        inv = tl.rsqrt(tl.sum(sq, 0) / WIDTH + 1e-6)
        score = tl.sum(dot, 0) * inv
        tl.store(stats + 2 * i, inv)
        tl.store(stats + 2 * i + 1, score)
        new_peak = tl.maximum(peak, score)
        old, new = tl.exp(peak - new_peak), tl.exp(score - new_peak)
        updated = ()
        for j in tl.static_range(tl.cdiv(WIDTH, TILE)):
            updated += (acc[j] * old + x[j] * (inv * new),)
        acc = updated
        den = den * old + new
        peak = new_peak
    for j in tl.static_range(tl.cdiv(WIDTH, TILE)):
        c = col + j * TILE
        tl.store(output + row * WIDTH + c, acc[j] / den, c < WIDTH)
    tl.store(stats + 2 * len(blocks), peak + tl.log(den))


@triton.jit
def _residual_attention_backward(
    blocks: tl.tuple,
    queries: tl.tensor,
    stats: tl.tensor,
    dy: tl.tuple,
    grads: tl.tuple,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    offset = token * WIDTH + col
    TILES: tl.constexpr = tl.cdiv(WIDTH, TILE)
    # Retain block values in their original precision until the reduction.
    inv = ()
    x = ()
    for i in tl.static_range(len(blocks)):
        inv += (tl.load(stats + token * (2 * len(blocks) + 1) + 2 * i),)
        for j in tl.static_range(TILES):
            x += (tl.load(blocks[i] + offset + j * TILE, col + j * TILE < WIDTH, 0.0),)

    # For v_i = RMSNorm(x_i), reconstruct dy·output as sum_i p_i (dy·v_i).
    # This avoids saving the full FP32 output for every head.
    deltas = ()
    terms = ()
    for h in tl.static_range(len(dy)):
        row = h * tl.num_programs(0) + token
        st = stats + row * (2 * len(blocks) + 1)
        lse = tl.load(st + 2 * len(blocks))
        delta = 0.0
        for i in tl.static_range(len(blocks)):
            score = tl.load(st + 2 * i + 1)
            p = tl.exp(score - lse)
            partial = tl.zeros((TILE,), tl.float32)
            for j in tl.static_range(TILES):
                g = tl.load(dy[h] + offset + j * TILE, col + j * TILE < WIDTH, 0.0)
                partial += g * x[i * TILES + j].to(tl.float32)
            dot = tl.sum(partial, 0) * inv[i]
            delta += p * dot
            terms += ((score, p, dot),)
        deltas += (delta,)

    # The RMSNorm correction dv·v uses the same two dot products.
    for i in tl.static_range(len(blocks)):
        if tl.constexpr(grads[i] is not None):
            for j in tl.static_range(TILES):
                c = col + j * TILE
                dv = tl.zeros((TILE,), tl.float32)
                correction = 0.0
                for h in tl.static_range(len(dy)):
                    q = tl.load(queries + h * WIDTH + c, c < WIDTH, 0.0) * (WIDTH**-0.5)
                    g = tl.load(dy[h] + token * WIDTH + c, c < WIDTH, 0.0)
                    score, p, dot = terms[h * len(blocks) + i]
                    alpha = dot - deltas[h]
                    correction += p * (dot + alpha * score)
                    dv += p * (g + alpha * q)
                value = x[i * TILES + j].to(tl.float32)
                dx = inv[i] * (dv - value * (inv[i] * correction / WIDTH))
                tl.store(grads[i] + token * WIDTH + c, dx, c < WIDTH)


def _tile(width: int) -> tuple[int, int]:
    tile = max(128, next_power_of_2(width) // 8)
    return tile, 4 if tile <= 512 else 8


class _ResidualAttention(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, queries: Tensor, *blocks: Tensor
    ) -> tuple[Tensor, ...]:
        width = queries.size(-1)
        heads = queries.numel() // width
        tokens = blocks[0].numel() // width
        out = blocks[0].new_empty((heads, *blocks[0].shape), dtype=torch.float32)
        stats = out.new_empty((heads, tokens, 2 * len(blocks) + 1))
        tile, warps = _tile(width)
        _residual_attention[(tokens, heads)](
            blocks, queries, out, stats, width, tile, num_warps=warps
        )
        ctx.save_for_backward(queries, stats, *blocks)
        # Unbind inside the function to receive each gradient without a stack.
        return out.unbind()

    @staticmethod
    def backward(ctx: FunctionCtx, *dy: Tensor) -> tuple[Tensor | None, ...]:
        queries, stats, *blocks = ctx.saved_tensors
        width = queries.size(-1)
        grads = tuple(
            torch.empty_like(x) if need else None
            for x, need in zip(blocks, ctx.needs_input_grad[1:], strict=True)
        )
        tile, warps = _tile(width)
        _residual_attention_backward[(stats.size(1),)](
            tuple(blocks),
            queries,
            stats,
            tuple(g.contiguous() for g in dy),
            grads,
            width,
            tile,
            num_warps=warps,
        )
        return (None, *grads)


def residual_attention(blocks: tuple[Tensor, ...], query: Tensor) -> tuple[Tensor, ...]:
    """Mix block sums per token. Only the residual stream receives gradients."""
    if query.requires_grad:
        raise ValueError("residual_attention requires frozen queries")
    with torch.cuda.device(query.device):
        return _ResidualAttention.apply(
            query.float().contiguous(), *(x.contiguous() for x in blocks)
        )
