"""Four-stream manifold-constrained hyper-connections with FP32 mixing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _hc_collapse(
    X: tl.tensor,
    Pre: tl.tensor,
    Y: tl.tensor,
    Inv: tl.tensor,
    DPre: tl.tensor,
    DX: tl.tensor,
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    out = tl.zeros([BLOCK], tl.float32)
    sq = tl.zeros([BLOCK], tl.float32)
    for i in tl.static_range(4):
        idx = (4 * row + i) * WIDTH + c
        x = tl.load(X + idx, c < WIDTH, 0.0).to(tl.float32)
        if DPre is None:
            if Pre is not None:
                out += tl.load(Pre + row * 4 + i) * x
            sq += x * x
        else:
            g = tl.load(Y + row * WIDTH + c, c < WIDTH, 0.0).to(tl.float32)
            tl.store(DPre + row * 4 + i, tl.sum(g * x, 0))
            if DX is not None:
                tl.store(DX + idx, g * tl.load(Pre + row * 4 + i), c < WIDTH)
    if DPre is None:
        if Y is not None:
            tl.store(Y + row * WIDTH + c, out, c < WIDTH)
        if Inv is not None:
            tl.store(Inv + row, tl.rsqrt(tl.sum(sq, 0) / (4 * WIDTH) + EPS))


def _collapse(
    x: Tensor, pre: Tensor, inv: Tensor | None = None, eps: float = 0.0
) -> Tensor:
    width = x.size(-1)
    out = x.new_empty((*x.shape[:-2], width))
    _hc_collapse[(out.numel() // width,)](
        x,
        pre,
        out,
        inv,
        None,
        None,
        eps,
        width,
        next_power_of_2(width),
        num_warps=8,
    )
    return out


class Collapse(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, pre: Tensor) -> Tensor:
        ctx.save_for_backward(x, pre)
        return _collapse(x, pre)

    @staticmethod
    def backward(ctx: FunctionCtx, dy: Tensor) -> tuple[Tensor, Tensor]:
        x, pre = ctx.saved_tensors
        dx, dpre = torch.empty_like(x), torch.empty_like(pre)
        width = x.size(-1)
        _hc_collapse[(dy.numel() // width,)](
            x,
            pre,
            dy.contiguous(),
            None,
            dpre,
            dx,
            0.0,
            width,
            next_power_of_2(width),
            num_warps=8,
        )
        return dx, dpre


@triton.jit
def _hc_post(
    X: tl.tensor,
    Residual: tl.tensor,
    Post: tl.tensor,
    Comb: tl.tensor,
    Y: tl.tensor,
    DX: tl.tensor,
    DR: tl.tensor,
    Partials: tl.tensor,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) // tl.cdiv(WIDTH, BLOCK)
    tile = tl.program_id(0) % tl.cdiv(WIDTH, BLOCK)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    idx = row * WIDTH + col
    x = tl.load(X + idx, col < WIDTH, 0.0).to(tl.float32)
    roff = 4 * row * WIDTH + col
    dx = tl.zeros([BLOCK], tl.float32)
    for i in tl.static_range(4):
        post = tl.load(Post + row * 4 + i)
        y = post * x
        dr = tl.zeros([BLOCK], tl.float32)
        if DX is not None:
            poff = (row * tl.cdiv(WIDTH, BLOCK) + tile) * 20
            gi = tl.load(Y + roff + i * WIDTH, col < WIDTH, 0.0).to(tl.float32)
            tl.store(Partials + poff + i, tl.sum(x * gi, 0))
            dx += post * gi
        for j in tl.static_range(4):
            rj = tl.load(Residual + roff + j * WIDTH, col < WIDTH, 0.0).to(tl.float32)
            if DX is None:
                y += tl.load(Comb + row * 16 + j * 4 + i) * rj
            else:
                tl.store(Partials + poff + 4 + j * 4 + i, tl.sum(rj * gi, 0))
                gj = tl.load(Y + roff + j * WIDTH, col < WIDTH, 0.0).to(tl.float32)
                dr += tl.load(Comb + row * 16 + i * 4 + j) * gj
        if DX is None:
            tl.store(Y + roff + i * WIDTH, y, col < WIDTH)
        else:
            tl.store(DR + roff + i * WIDTH, dr, col < WIDTH)
    if DX is not None:
        tl.store(DX + idx, dx, col < WIDTH)


class Post(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, update: Tensor, residual: Tensor, post: Tensor, comb: Tensor
    ) -> Tensor:
        ctx.save_for_backward(update, residual, post, comb)
        width = update.size(-1)
        out = torch.empty_like(residual)
        _hc_post[(triton.cdiv(width, 512) * (update.numel() // width),)](
            update, residual, post, comb, out, None, None, None, width, 512, num_warps=4
        )
        return out

    @staticmethod
    def backward(ctx: FunctionCtx, dy: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        update, residual, post, comb = ctx.saved_tensors
        width = update.size(-1)
        rows, tiles = update.numel() // width, triton.cdiv(width, 256)
        dx, dr = torch.empty_like(update), torch.empty_like(residual)
        parts = post.new_empty((rows, tiles, 20))
        _hc_post[(tiles * rows,)](
            update,
            residual,
            post,
            comb,
            dy.contiguous(),
            dx,
            dr,
            parts,
            width,
            256,
            num_warps=1,
        )
        dp, dc = parts.sum(1).split([4, 16], dim=-1)
        return dx, dr, dp.view_as(post), dc.view_as(comb)


@triton.jit
def _hc_sinkhorn(
    Projected: tl.tensor,
    Inv: tl.tensor,
    Scale: tl.tensor,
    Base: tl.tensor,
    Pre: tl.tensor,
    Post: tl.tensor,
    Comb: tl.tensor,
    DProjected: tl.tensor,
    Correction: tl.tensor,
    Partials: tl.tensor,
    N: int,
    WIDTH: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # A warp owns complete matrices. In backward, recompute the normalizers
    # in registers and walk them in reverse instead of saving every 4x4 state.
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 4)
    inv = tl.load(Inv + t, t < N, 0.0)
    i = t[:, None] * 24 + col[None, :]
    a = tl.load(Projected + i, t[:, None] < N, 0.0)
    b = tl.load(Projected + i + 4, t[:, None] < N, 0.0)
    sa = tl.load(Scale)
    sb = tl.load(Scale + 1)
    sc = tl.load(Scale + 2)
    p = tl.sigmoid(a * inv[:, None] * sa + tl.load(Base + col)[None, :])
    u = tl.sigmoid(b * inv[:, None] * sb + tl.load(Base + col + 4)[None, :])
    k = col[:, None] * 4 + col[None, :]
    j = t[:, None, None] * 24 + (8 + k)[None, :, :]
    c = tl.load(Projected + j, t[:, None, None] < N, 0.0)
    logits = c * inv[:, None, None] * sc + tl.load(Base + 8 + k)[None, :, :]
    exp = tl.exp(logits - tl.max(logits, 2)[:, :, None])
    prob = exp / tl.sum(exp, 2)[:, :, None]
    mat = prob + EPS
    # First normalize columns, then alternate between rows and columns.
    weights = ()
    for step in tl.static_range(2 * ITERS - 1):
        if step % 2 == 0:
            denom = tl.sum(mat, 1)[:, None, :] + EPS
        else:
            denom = tl.sum(mat, 2)[:, :, None] + EPS
        mat = mat / denom
        weights += (denom,)

    gate = t[:, None] * 4 + col[None, :]
    idx = t[:, None, None] * 16 + k[None, :, :]
    if DProjected is None:
        tl.store(Pre + gate, p + EPS, t[:, None] < N)
        tl.store(Post + gate, 2 * u, t[:, None] < N)
        tl.store(Comb + idx, mat, t[:, None, None] < N)
    else:
        g = tl.load(Comb + idx, t[:, None, None] < N, 0.0)
        for step in tl.static_range(2 * ITERS - 2, -1, -1):
            if step % 2 == 0:
                dot = tl.sum(g * mat, 1)[:, None, :]
            else:
                dot = tl.sum(g * mat, 2)[:, :, None]
            g = (g - dot) / weights[step]
            mat = mat * weights[step]
        dp = tl.load(Pre + gate, t[:, None] < N, 0.0)
        du = tl.load(Post + gate, t[:, None] < N, 0.0)
        da = dp * p * (1 - p)
        db = du * 2 * u * (1 - u)
        dc = prob * (g - tl.sum(prob * g, 2)[:, :, None])
        if Partials is not None:
            # Per-token bias and gain derivatives, before multiplying by
            # potentially zero gains. Reduce across tokens in a fixed order.
            off = t * 27
            tl.store(Partials + off[:, None] + col[None, :], da, t[:, None] < N)
            tl.store(Partials + off[:, None] + 4 + col[None, :], db, t[:, None] < N)
            tl.store(
                Partials + off[:, None, None] + 8 + k[None, :, :],
                dc,
                t[:, None, None] < N,
            )
            tl.store(Partials + off + 24, tl.sum(da * a, 1) * inv, t < N)
            tl.store(Partials + off + 25, tl.sum(db * b, 1) * inv, t < N)
            tl.store(Partials + off + 26, tl.sum(tl.sum(dc * c, 2), 1) * inv, t < N)
        da = (da * sa) * inv[:, None]
        db = (db * sb) * inv[:, None]
        dc = (dc * sc) * inv[:, None, None]
        tl.store(DProjected + i, da, t[:, None] < N)
        tl.store(DProjected + i + 4, db, t[:, None] < N)
        tl.store(DProjected + j, dc, t[:, None, None] < N)
        d = tl.sum(a * da + b * db, 1) + tl.sum(tl.sum(c * dc, 2), 1)
        tl.store(Correction + t, -inv * inv * d / (4 * WIDTH), t < N)


@triton.jit
def _hc_read_grad(
    X: tl.tensor,
    Pre: tl.tensor,
    Grad: tl.tensor,
    Residual: tl.tensor,
    Logits: tl.tensor,
    Weights: tl.tensor,
    Corr: tl.tensor,
    DX: tl.tensor,
    DPre: tl.tensor,
    N: int,
    WIDTH: tl.constexpr,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # Multiply the narrow mixing gradients by the coefficients and
    # accumulate projection, RMSNorm, pre-mix and residual before one store.
    t = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    s = tl.program_id(1)
    tile = tl.program_id(2)
    d = tile * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 32)
    dc = tl.load(
        Logits + 24 * t[:, None] + k[None, :], (t[:, None] < N) & (k[None, :] < 24), 0.0
    )
    w = tl.load(
        Weights + k[:, None] * (4 * WIDTH) + s * WIDTH + d[None, :],
        (k[:, None] < 24) & (d[None, :] < WIDTH),
        0.0,
    )
    mask = (t[:, None] < N) & (d[None, :] < WIDTH)
    p = tl.load(Pre + t * 4 + s, t < N, 0.0)
    c = tl.load(Corr + t, t < N, 0.0)
    off = (4 * t[:, None] + s) * WIDTH + d[None, :]
    g = tl.load(Grad + t[:, None] * WIDTH + d[None, :], mask, 0.0).to(tl.float32)
    r = tl.load(Residual + off, mask, 0.0).to(tl.float32)
    x = tl.load(X + off, mask, 0.0).to(tl.float32)
    dot = tl.dot(dc, w, input_precision="tf32x3")
    dx = r + p[:, None] * g + (c[:, None] * x + dot)
    tl.store(DX + off, dx, mask)
    if DPre is not None:
        dp = tl.sum(g * x, 1)
        tl.store(DPre + (t * 4 + s) * tl.cdiv(WIDTH, BLOCK) + tile, dp, t < N)


@triton.jit
def _hc_pack_coefficients(
    W: tl.tensor, Out: tl.tensor, N: tl.constexpr, BLOCK: tl.constexpr
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(W + i, i < N, 0.0)
    for part in tl.static_range(3):
        term = w.to(tl.bfloat16)
        tl.store(Out + part * N + i, term, i < N)
        w -= term.to(tl.float32)


class _ReadCtx(FunctionCtx):
    eps: float
    iters: int
    immediate: bool


def _project(x: Tensor, fn: Tensor) -> Tensor:
    # Split each FP32 coefficient into a BF16 leading term and residuals.
    # One tensor-core GEMM reads the wide BF16 stream once. All three
    # products accumulate into FP32, then combine along the narrow axis.
    packed = x.new_empty((3 * fn.size(0), fn.size(1)))
    _hc_pack_coefficients[(triton.cdiv(fn.numel(), 1024),)](
        fn, packed, fn.numel(), 1024
    )
    raw = torch.mm(x.view(-1, fn.size(1)), packed.T, out_dtype=torch.float32)
    return raw.view(-1, 3, 24).sum(1)


class Read(Function):
    @staticmethod
    def forward(
        ctx: _ReadCtx,
        x: Tensor,
        pre_mix: Tensor | None,
        fn: Tensor,
        scale: Tensor,
        base: Tensor,
        norm_eps: float,
        iters: int,
        eps: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        width = x.size(-1)
        n = x.numel() // (4 * width)
        inv = scale.new_empty(n, dtype=torch.float32)
        if pre_mix is None:
            # Same-layer gates depend on the norm before we can collapse.
            _hc_collapse[(n,)](
                x,
                None,
                None,
                inv,
                None,
                None,
                norm_eps,
                width,
                next_power_of_2(width),
                num_warps=8,
            )
        else:
            y = _collapse(x, pre_mix, inv, norm_eps)
        projected = _project(x, fn)
        pre = inv.new_empty(x.shape[:-1])
        post = torch.empty_like(pre)
        comb = pre.new_empty((*pre.shape, 4))
        _hc_sinkhorn[(triton.cdiv(n, 2),)](
            projected,
            inv,
            scale,
            base,
            pre,
            post,
            comb,
            None,
            None,
            None,
            n,
            x.size(-1),
            iters,
            eps,
            2,
            num_warps=1,
        )
        ctx.iters, ctx.eps = iters, eps
        ctx.immediate = pre_mix is None
        if pre_mix is None:
            pre_mix = pre
            y = _collapse(x, pre)
        ctx.save_for_backward(x, pre_mix, fn, scale, base, projected, inv)
        return y, x, pre, post, comb

    @staticmethod
    def backward(
        ctx: _ReadCtx,
        dy: Tensor,
        dr: Tensor,
        dp: Tensor,
        du: Tensor,
        dc: Tensor,
    ) -> tuple[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        None,
        None,
        None,
    ]:
        x, pre_mix, fn, scale, base, projected, inv = ctx.saved_tensors
        n = inv.numel()
        width = x.size(-1)
        dy = dy.contiguous()
        if ctx.immediate:
            # The collapse gradient also contributes to this read's logits.
            local = torch.empty_like(pre_mix)
            _hc_collapse[(n,)](
                x,
                None,
                dy,
                None,
                local,
                None,
                0.0,
                width,
                next_power_of_2(width),
                num_warps=8,
            )
            dp = local.add_(dp)
        grad = torch.empty_like(projected)
        correction = torch.empty_like(inv)
        partials = inv.new_empty((n, 27)) if any(ctx.needs_input_grad[3:5]) else None
        _hc_sinkhorn[(triton.cdiv(n, 2),)](
            projected,
            inv,
            scale,
            base,
            dp.contiguous(),
            du.contiguous(),
            dc.contiguous(),
            grad,
            correction,
            partials,
            n,
            x.size(-1),
            ctx.iters,
            ctx.eps,
            2,
            num_warps=1,
        )
        tiles = triton.cdiv(width, 64)
        parts = None if ctx.immediate else pre_mix.new_empty((*pre_mix.shape, tiles))
        dx = torch.empty_like(x)
        _hc_read_grad[(triton.cdiv(n, 16), 4, tiles)](
            x,
            pre_mix,
            dy,
            dr.contiguous(),
            grad,
            fn,
            correction,
            dx,
            parts,
            n,
            width,
            16,
            64,
            num_warps=1,
        )
        dpre = parts.sum(-1) if parts is not None else None
        dbase = dscale = dfn = None
        if partials is not None:
            dbase, dscale = partials.sum(0).split([24, 3])
        if ctx.needs_input_grad[2]:
            # Split the narrow gradient instead of expanding the wide input to FP32.
            dfn = _project(x.view(n, -1).T, grad.T.contiguous()).T.contiguous()
        return dx, dpre, dfn, dscale, dbase, None, None, None
