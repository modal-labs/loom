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
    NORMALIZE_VALUES: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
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
        q += (tl.load(queries + head * WIDTH + c, c < WIDTH, 0.0) * SCALE,)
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
        inv = tl.rsqrt(tl.sum(sq, 0) / WIDTH + EPS)
        score = tl.sum(dot, 0) * inv
        tl.store(stats + 2 * i, inv)
        tl.store(stats + 2 * i + 1, score)
        new_peak = tl.maximum(peak, score)
        old, new = tl.exp(peak - new_peak), tl.exp(score - new_peak)
        updated = ()
        for j in tl.static_range(tl.cdiv(WIDTH, TILE)):
            updated += (acc[j] * old + x[j] * (inv * new if NORMALIZE_VALUES else new),)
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
    NORMALIZE_VALUES: tl.constexpr,
    SCALE: tl.constexpr,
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
            dot = tl.sum(partial, 0)
            if NORMALIZE_VALUES:
                dot *= inv[i]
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
                    q = tl.load(queries + h * WIDTH + c, c < WIDTH, 0.0) * SCALE
                    g = tl.load(dy[h] + token * WIDTH + c, c < WIDTH, 0.0)
                    score, p, dot = terms[h * len(blocks) + i]
                    alpha = dot - deltas[h]
                    if NORMALIZE_VALUES:
                        correction += p * (dot + alpha * score)
                        dv += p * (g + alpha * q)
                    else:
                        correction += p * alpha * score
                        dv += p * (g + alpha * inv[i] * q)
                value = x[i * TILES + j].to(tl.float32)
                if NORMALIZE_VALUES:
                    dx = inv[i] * (dv - value * (inv[i] * correction / WIDTH))
                else:
                    dx = dv - value * (inv[i] * inv[i] * correction / WIDTH)
                tl.store(grads[i] + token * WIDTH + c, dx, c < WIDTH)


def _tile(width: int) -> tuple[int, int]:
    tile = max(128, next_power_of_2(width) // 8)
    return tile, 4 if tile <= 512 else 8


class _Context(FunctionCtx):
    normalize_values: bool
    scale: float


class _ResidualAttention(Function):
    @staticmethod
    def forward(
        ctx: _Context,
        queries: Tensor,
        normalize_values: bool,
        scale: float,
        eps: float,
        *blocks: Tensor,
    ) -> tuple[Tensor, ...]:
        ctx.normalize_values = normalize_values
        ctx.scale = scale
        width = queries.size(-1)
        heads = queries.numel() // width
        tokens = blocks[0].numel() // width
        # Raw residuals feed the next BF16 projection. Round on the store
        # instead of materializing an FP32 activation and its gradient.
        dtype = torch.float32 if normalize_values else blocks[-1].dtype
        out = blocks[0].new_empty((heads, *blocks[0].shape), dtype=dtype)
        stats = out.new_empty((heads, tokens, 2 * len(blocks) + 1), dtype=torch.float32)
        tile, warps = _tile(width)
        _residual_attention[(tokens, heads)](
            blocks,
            queries,
            out,
            stats,
            width,
            tile,
            normalize_values,
            scale,
            eps,
            num_warps=warps,
        )
        ctx.save_for_backward(queries, stats, *blocks)
        # Unbind inside the function to receive each gradient without a stack.
        return out.unbind()

    @staticmethod
    def backward(ctx: _Context, *dy: Tensor) -> tuple[Tensor | None, ...]:
        queries, stats, *blocks = ctx.saved_tensors
        width = queries.size(-1)
        grads = tuple(
            torch.empty_like(x) if need else None
            for x, need in zip(blocks, ctx.needs_input_grad[4:], strict=True)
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
            ctx.normalize_values,
            ctx.scale,
            num_warps=warps,
        )
        return (None, None, None, None, *grads)


def residual_attention(
    blocks: tuple[Tensor, ...],
    query: Tensor,
    *,
    normalize_values: bool = True,
    scale: float | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, ...]:
    """Mix residuals with RMS-normalized keys and frozen queries.

    Normalized values return FP32. Raw values retain the live residual dtype.
    """
    if query.requires_grad:
        raise ValueError("residual_attention requires frozen queries")
    with torch.cuda.device(query.device):
        return _ResidualAttention.apply(
            query.float().contiguous(),
            normalize_values,
            query.size(-1) ** -0.5 if scale is None else scale,
            eps,
            *(x.contiguous() for x in blocks),
        )
