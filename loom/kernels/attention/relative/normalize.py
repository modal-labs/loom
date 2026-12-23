"""Fixed per-head reductions for relative attention with frozen gains."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...autograd import Function, FunctionCtx


@triton.jit
def _clip(
    X: tl.tensor,
    Gain: tl.tensor,
    Out: tl.tensor,
    Dy: tl.tensor,
    row: tl.tensor,
    head: tl.tensor,
    tau: tl.tensor,
    LIMIT: tl.constexpr,
    D: tl.constexpr,
) -> None:
    col = tl.arange(0, D)
    i = row[:, None] * D + col[None, :]
    x = tl.load(X + i).to(tl.float32)
    if Gain is not None:
        gain = tl.load(Gain + head[:, None] * D + col[None, :]).to(tl.float32)
        x *= gain
    norm = tl.sqrt(tl.sum(x * x, 1))
    ratio = LIMIT / (norm + 1e-6)
    scale = tl.minimum(ratio, 1.0)
    if Dy is None:
        y = x * scale[:, None]
        if tau is not None:
            # Global attention rounds the clipped projection before scaling.
            y = y.to(X.dtype.element_ty).to(tl.float32) * tau
    else:
        dy = tl.load(Dy + i).to(tl.float32)
        if tau is not None:
            dy = (dy * tau).to(X.dtype.element_ty).to(tl.float32)
        dot = tl.sum(x * dy, 1)
        correction = tl.where(
            (ratio <= 1.0) & (norm > 0), dot / (norm * (norm + 1e-6)), 0.0
        )
        y = (dy - x * correction[:, None]) * scale[:, None]
        if Gain is not None:
            y *= gain
    tl.store(Out + i, y)


@triton.jit
def _normalize(
    x: tl.tuple,
    out: tl.tuple,
    dy: tl.tuple,
    QGain: tl.tensor,
    RGain: tl.tensor,
    Positions: tl.tensor,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    LIMIT: tl.constexpr,
    REL_LIMIT: tl.constexpr,
    EPS: tl.constexpr,
    FLOOR: tl.constexpr,
    ALPHA: tl.constexpr,
) -> None:
    # Each program handles query and relative heads or a group of KV heads.
    # The tile is independent of the token count, including singleton decode.
    token = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * BLOCK
    heads = start + tl.arange(0, BLOCK)
    if start < H:
        row = token * H + heads
        tau = None
        if Positions is not None:
            ratio = (tl.load(Positions + token) + 1).to(tl.float32) / FLOOR
            tau = 1.0 + ALPHA * tl.log(tl.maximum(1.0, ratio))
        _clip(x[0], QGain, out[0], dy[0], row, heads, tau, LIMIT, D)
        _clip(x[3], RGain, out[3], dy[3], row, heads, tau, REL_LIMIT, R)
    else:
        row = token * KV + heads - H
        _clip(x[1], None, out[1], dy[1], row, None, None, LIMIT, D)
        i = row[:, None] * D + tl.arange(0, D)[None, :]
        v = tl.load(x[2] + i).to(tl.float32)
        inv = tl.rsqrt(tl.sum(v * v, 1) / D + EPS)
        y = v * inv[:, None]
        if tl.constexpr(dy[2] is not None):
            dv = tl.load(dy[2] + i).to(tl.float32)
            dot = tl.sum(dv * y, 1) / D
            y = (dv - y * dot[:, None]) * inv[:, None]
        tl.store(out[2] + i, y)


type _Projections = tuple[Tensor, Tensor, Tensor, Tensor]
type _Params = tuple[float, float, float, int, float]


class _Context(
    FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]
):
    params: _Params


def _run(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    r: Tensor,
    q_gain: Tensor,
    r_gain: Tensor,
    positions: Tensor | None,
    params: _Params,
    dy: tuple[Tensor | None, ...] = (None, None, None, None),
) -> _Projections:
    h, d = q_gain.shape
    kv = k.size(-2)
    block = math.gcd(8, h, kv)
    out = (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(r),
    )
    with torch.cuda.device(q.device):
        _normalize[(q.numel() // (h * d), (h + kv) // block)](
            (q, k, v, r),
            out,
            dy,
            q_gain,
            r_gain,
            positions,
            h,
            kv,
            d,
            r_gain.size(1),
            block,
            *params,
        )
    return out


class NormalizeProjections(Function):
    @staticmethod
    def forward(
        ctx: _Context,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        r: Tensor,
        q_gain: Tensor,
        r_gain: Tensor,
        positions: Tensor | None,
        params: _Params,
    ) -> _Projections:
        assert q.is_cuda
        assert not q_gain.requires_grad and not r_gain.requires_grad
        assert q.size(-1) == k.size(-1) == 128 and r.size(-1) == 16
        assert q.shape[:-1] == r.shape[:-1] and k.shape == v.shape
        assert q.shape[:2] == k.shape[:2]
        ctx.params = params
        ctx.save_for_backward(q, k, v, r, q_gain, r_gain, positions)
        return _run(q, k, v, r, q_gain, r_gain, positions, params)

    @staticmethod
    def backward(ctx: _Context, *dy: Tensor) -> tuple[Tensor | None, ...]:
        return (
            *_run(*ctx.saved_tensors, ctx.params, tuple(g.contiguous() for g in dy)),
            None,
            None,
            None,
            None,
        )
