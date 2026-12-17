"""Window attention with one bias and one gradient per (query, head, lag).

For query i, only keys in [i + prefix - W + 1, i + prefix] can contribute.
The packed position limits that interval at document boundaries. Backward
lays each tile out in key order, so its two passes share contiguous rows of
probabilities and score gradients even though the learned bias is by lag.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...autograd import Function, FunctionCtx
from ...triton_utils import next_power_of_2


@triton.jit
def _relative_query_rows(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Bias: tl.tensor,
    Pos: tl.tensor,
    Out: tl.tensor,
    LSE: tl.tensor,
    DO: tl.tensor,
    Delta: tl.tensor,
    DQ: tl.tensor,
    DB: tl.tensor,
    T: tl.tensor,
    S: tl.tensor,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BWD: tl.constexpr,
) -> None:
    row = tl.program_id(0) * M
    h = tl.program_id(1)
    b = tl.program_id(2)
    i = row + tl.arange(0, M)
    d = tl.arange(0, D)
    offs = (b * T + i) * H + h
    ptr = offs[:, None] * D + d[None, :]
    pos = tl.load(Pos + b * T + i, mask=i < T, other=0)
    q = tl.load(Q + ptr, mask=i[:, None] < T, other=0.0)
    acc = tl.full([M, D], 0.0, tl.float32)
    scale: tl.constexpr = D**-0.5
    if BWD:
        do = tl.load(DO + ptr, mask=i[:, None] < T, other=0.0)
        lse = tl.load(LSE + offs, mask=i < T, other=0.0)
        delta = tl.load(Delta + offs, mask=i < T, other=0.0)
    else:
        m = tl.full([M], -float("inf"), tl.float32)
        denom = tl.full([M], 0.0, tl.float32)
    # The union of M consecutive windows fits in W + M columns.
    for j0 in range(0, W + M, N):
        j = row + S - T - W + j0 + tl.arange(0, N)
        kptr = ((b * S + j) * (H // G) + h // G)[:, None] * D + d[None, :]
        k = tl.load(K + kptr, mask=(j[:, None] >= 0) & (j[:, None] < S), other=0.0)
        lag = i[:, None] + S - T - j[None, :]
        index = offs[:, None].to(tl.int64) * (W + M) + j0 + tl.arange(0, N)[None, :]
        bias = tl.load(Bias + index, mask=(i[:, None] < T), other=0.0)
        score = tl.dot(q, tl.trans(k)) * scale + bias.to(tl.float32)
        valid = (lag >= 0) & (lag <= pos[:, None]) & (lag < W) & (j[None, :] >= 0)
        score = tl.where(valid, score, -float("inf"))
        v = tl.load(V + kptr, mask=(j[:, None] >= 0) & (j[:, None] < S), other=0.0)
        if BWD:
            p = tl.exp2((score - lse[:, None]) * 1.4426950408889634)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            # Each backward tile reads its bias exactly once. Replace those
            # same locations with P for the KV pass. dScore is also dBias.
            tl.store(Bias + index, p, mask=i[:, None] < T)
            tl.store(DB + index, ds, mask=i[:, None] < T)
            acc = tl.dot(ds.to(q.dtype), k, acc)
        else:
            nm = tl.maximum(m, tl.max(score, axis=1))
            base = tl.where(nm == -float("inf"), 0.0, nm)
            alpha = tl.exp2((m - base) * 1.4426950408889634)
            p = tl.exp2((score - base[:, None]) * 1.4426950408889634)
            denom = denom * alpha + tl.sum(p, axis=1)
            acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
            m = nm
    if BWD:
        tl.store(DQ + ptr, acc * scale, mask=i[:, None] < T)
    else:
        tl.store(Out + ptr, acc / denom[:, None], mask=i[:, None] < T)
        tl.store(LSE + offs, m + tl.log(denom), mask=i < T)


@triton.jit
def _relative_kv_rows(
    Q: tl.tensor,
    DO: tl.tensor,
    P: tl.tensor,
    DS: tl.tensor,
    DK: tl.tensor,
    DV: tl.tensor,
    T: tl.tensor,
    S: tl.tensor,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
) -> None:
    # Shift the first KV block left when a CP prefix splits a tile. Query
    # tiles then start on multiples of M in both backward passes.
    tl.static_assert(M == N)
    col = tl.program_id(0) * N - ((T - S) & (N - 1))
    g = tl.program_id(1)
    b = tl.program_id(2)
    j = col + tl.arange(0, N)
    d = tl.arange(0, D)
    kptr = ((b * S + j) * (H // G) + g)[:, None] * D + d[None, :]
    dk = tl.full([N, D], 0.0, tl.float32)
    dv = tl.full([N, D], 0.0, tl.float32)
    scale: tl.constexpr = D**-0.5
    # Keep each KV tile on one CTA for an ordered reduction over query heads.
    for grp in range(G):
        h = g * G + grp
        for i0 in range(0, W + N, M):
            i = col + T - S + i0 + tl.arange(0, M)
            offs = (b * T + i) * H + h
            qptr = offs[:, None] * D + d[None, :]
            mask = (i >= 0) & (i < T)
            q = tl.load(Q + qptr, mask=mask[:, None], other=0.0)
            do = tl.load(DO + qptr, mask=mask[:, None], other=0.0)
            # Transpose the same contiguous score tile written by the Q pass.
            idx = (
                offs[None, :].to(tl.int64) * (W + M)
                + (W - i0)
                + tl.arange(0, N)[:, None]
            )
            p = tl.load(P + idx, mask=mask[None, :], other=0.0)
            ds = tl.load(DS + idx, mask=mask[None, :], other=0.0)
            dv = tl.dot(p, do, dv)
            dk = tl.dot(ds, q, dk)
    tl.store(DK + kptr, dk * scale, mask=(j[:, None] >= 0) & (j[:, None] < S))
    tl.store(DV + kptr, dv, mask=(j[:, None] >= 0) & (j[:, None] < S))


@triton.jit
def _relative_delta(
    Out: tl.tensor,
    DO: tl.tensor,
    DLSE: tl.tensor,
    D: tl.tensor,
    R: tl.tensor,
    N: tl.constexpr,
    M: tl.constexpr,
) -> None:
    i = tl.program_id(0) * M + tl.arange(0, M)
    x = i[:, None] * N + tl.arange(0, N)[None, :]
    y = tl.load(Out + x, mask=i[:, None] < R, other=0.0).to(tl.float32)
    dy = tl.load(DO + x, mask=i[:, None] < R, other=0.0).to(tl.float32)
    dl = tl.load(DLSE + i, mask=i < R, other=0.0)
    tl.store(D + i, tl.sum(y * dy, axis=1) - dl, mask=i < R)


@triton.jit
def _relative_projection(
    R: tl.tensor,
    Bank: tl.tensor,
    Scratch: tl.tensor,
    Grad: tl.tensor,
    Rows: tl.tensor,
    H: tl.constexpr,
    W: tl.constexpr,
    Rank: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BWD: tl.constexpr,
) -> None:
    # In a 64-query tile, query i sees lag j at column W + i - j.
    # Group tokens with the same shift. The whole CTA shares one small
    # bank tile, and each large scratch row is read and written in order.
    group = tl.program_id(1) * M + tl.arange(0, M)
    shift = tl.program_id(2) % 64
    batch = tl.program_id(2) // 64
    token = (group // H) * 64 + shift
    row = token * H + group % H
    d = tl.arange(0, D)
    offs = (batch * Rows + row[:, None]).to(tl.int64)
    rptr = R + offs * Rank + d[None, :]
    valid = (row[:, None] < Rows) & (d[None, :] < Rank)
    if BWD:
        acc = tl.full((M, D), 0.0, tl.float32)
    else:
        r = tl.load(rptr, mask=valid, other=0.0)
    for step in range(0, (W + 64 if BWD else N), N):
        col = tl.program_id(0) * N + step + tl.arange(0, N)
        lag = W + shift - col
        visible = (lag >= 0) & (lag < W)
        bank = tl.load(
            Bank + d[:, None] * W + lag[None, :],
            mask=visible[None, :] & (d[:, None] < Rank),
            other=0.0,
        )
        idx = offs * (W + 64) + col[None, :]
        mask = (row[:, None] < Rows) & (col[None, :] < W + 64)
        if BWD:
            ds = tl.load(Scratch + idx, mask=mask, other=0.0)
            acc = tl.dot(ds, tl.trans(bank), acc)
            if Grad is not None:
                tl.store(
                    Grad + offs * W + lag[None, :], ds, mask=mask & visible[None, :]
                )
        else:
            tl.store(Scratch + idx, tl.dot(r, bank), mask=mask)
    if BWD:
        tl.store(rptr, acc, mask=valid)


def _project(
    rows: Tensor,
    bank: Tensor,
    scratch: Tensor,
    batch: int,
    heads: int,
    *,
    backward: bool = False,
    grad: Tensor | None = None,
) -> None:
    count, rank = rows.shape
    width = bank.size(1)
    block = max(16, next_power_of_2(rank))
    nrows, cols = (32, 128) if backward else (64, 64)
    tiles = triton.cdiv(count // (batch * heads), 64)
    grid = (
        1 if backward else triton.cdiv(width + 64, cols),
        triton.cdiv(tiles * heads, nrows),
        batch * 64,
    )
    _relative_projection[grid](
        rows,
        bank,
        scratch,
        grad,
        count // batch,
        heads,
        width,
        rank,
        block,
        nrows,
        cols,
        backward,
        num_warps=2,
        num_stages=2,
    )


class _WindowCtx(FunctionCtx):
    lengths: tuple[int, ...]


class RelativeWindow(Function):
    """Causal BF16 window with a differentiable low-rank bias and log normalizer."""

    @staticmethod
    def forward(
        ctx: _WindowCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        r: Tensor,
        bank: Tensor,
        pos: Tensor,
        lengths: tuple[int, ...],
        batch_invariant: bool,
    ) -> tuple[Tensor, Tensor]:
        b, t, h, d = q.shape
        width = bank.size(1)
        use_fa4 = (
            bool(lengths)
            and b == 1
            and width & (width - 1) == 0
            and torch.cuda.get_device_capability(q.device)[0] == 10
        )
        ctx.lengths = lengths if use_fa4 else ()
        if use_fa4:
            from .relative_fa4 import relative_fa4_forward

            with torch.cuda.device(q.device):
                o, lse = relative_fa4_forward(
                    q, k, v, r, bank, pos, lengths, batch_invariant
                )
        else:
            shape = t, k.size(1), h, h // k.size(2), d, bank.size(-1)
            o = torch.empty_like(q)
            lse = torch.empty((b, t, h), device=q.device, dtype=torch.float32)
            with torch.cuda.device(q.device):
                scratch = r.new_empty((r.size(0), bank.size(1) + 64))
                _project(r, bank.contiguous(), scratch, b, h)
                inputs = q, k, v, scratch, pos, o, lse
                _relative_query_rows[(triton.cdiv(t, 64), h, b)](
                    *inputs,
                    None,
                    None,
                    None,
                    None,
                    *shape,
                    64,
                    64,
                    False,
                    num_warps=4,
                    num_stages=2,
                )
        # Retain only the low-rank rows. Rebuild their projection without
        # replaying attention or storing the full bias between passes.
        ctx.save_for_backward(q, k, v, r, bank, pos, o, lse)
        return o, lse

    @staticmethod
    def backward(
        ctx: _WindowCtx, do: Tensor, dl: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, None, None, None]:
        q, k, v, r, bank, pos, o, lse = ctx.saved_tensors
        if ctx.lengths and not ctx.needs_input_grad[4]:
            from .relative_fa4_backward import (
                relative_fa4_backward,
                supports_relative_fa4_backward,
            )

            if supports_relative_fa4_backward(q, bank, ctx.lengths):
                with torch.cuda.device(q.device):
                    grads = relative_fa4_backward(
                        q, k, v, r, bank, o, lse, do.contiguous(), dl, ctx.lengths
                    )
                return *grads, None, None, None, None

        b, t, h, d = q.shape
        s, g, w = k.size(1), h // k.size(2), bank.size(-1)
        shape = t, s, h, g, d, w
        bank = bank.contiguous()
        do = do.contiguous()
        delta = torch.empty_like(lse)
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        scratch = r.new_empty((r.size(0), w + 64))
        ds = torch.empty_like(scratch)
        dr = dbank = None
        with torch.cuda.device(q.device):
            _project(r, bank, scratch, b, h)
            _relative_delta[(triton.cdiv(t * h * b, 8),)](
                o, do, dl.contiguous(), delta, t * h * b, d, 8
            )
            inputs = q, k, v, scratch, pos, o, lse
            _relative_query_rows[(triton.cdiv(t, 64), h, b)](
                *inputs,
                do,
                delta,
                dq,
                ds,
                *shape,
                64,
                32,
                True,
                num_warps=4,
                num_stages=3,
            )
            cols = triton.cdiv(t, 64) + triton.cdiv(s - t, 64)
            _relative_kv_rows[(cols, h // g, b)](
                q, do, scratch, ds, dk, dv, *shape, 64, 64, num_warps=4, num_stages=2
            )
            if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
                # Once KV has consumed P, that storage can hold dense dBias
                # for the optional bank gradient. LoRA leaves the bank frozen.
                grad = (
                    scratch.flatten()[: r.size(0) * w].view(-1, w)
                    if ctx.needs_input_grad[4]
                    else None
                )
                dr = torch.empty_like(r)
                _project(dr, bank, ds, b, h, backward=True, grad=grad)
                if grad is not None:
                    dbank = r.T @ grad
        return dq, dk, dv, dr, dbank, None, None, None
