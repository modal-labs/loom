"""Triton gradients for sparse attention with shared or separate K/V."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .triton_reduce import Meta, fold


@triton.jit
def softmax_delta(
    Out: tl.tensor, DO: tl.tensor, Delta: tl.tensor, V: tl.constexpr
) -> None:
    r = tl.program_id(0) * 8 + tl.arange(0, 8)
    offs = r[:, None].to(tl.int64) * V + tl.arange(0, V)[None, :]
    prod = tl.load(Out + offs).to(tl.float32) * tl.load(DO + offs).to(tl.float32)
    tl.store(Delta + r, tl.sum(prod, 1))


@triton.jit
def _prob_grad(
    Q: tl.tensor,
    KV: tl.tensor,
    ID: tl.tensor,
    LSE: tl.tensor,
    DO: tl.tensor,
    Delta: tl.tensor,
    P: tl.tensor,
    DS: tl.tensor,
    scale: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
) -> None:
    # K-major P and dS feed both dQ and the grouped reduction below.
    t = tl.program_id(0) // (K // B)
    r = tl.program_id(0) * B + tl.arange(0, B)
    h = t * H + tl.arange(0, H)
    key = tl.load(ID + r)
    active = key >= 0
    kbase = tl.maximum(0, key) * STRIDE
    logits = tl.full((B, H), 0.0, tl.float32)
    dp = tl.full((B, H), 0.0, tl.float32)
    for i in tl.static_range(V // 128):
        d = i * 128 + tl.arange(0, 128)
        x = tl.load(KV + kbase[:, None] + d[None, :])
        q = tl.load(Q + h[:, None] * D + d[None, :])
        dy = tl.load(DO + h[:, None] * V + d[None, :])
        logits = tl.dot(x, tl.trans(q), logits)
        if STRIDE != D:
            x = tl.load(KV + kbase[:, None] + D + d[None, :])
        dp = tl.dot(x, tl.trans(dy), dp)
    if D > V:
        tail = V + tl.arange(0, D - V)
        x_tail = tl.load(KV + kbase[:, None] + tail[None, :])
        q_tail = tl.load(Q + h[:, None] * D + tail[None, :])
        logits = tl.dot(x_tail, tl.trans(q_tail), logits)
    lse = tl.load(LSE + h)
    delta = tl.load(Delta + h)
    p = tl.where(active[:, None], tl.exp(logits * scale - lse[None, :]), 0.0)
    ds = (dp - delta[None, :]) * p * scale
    offsets = r[:, None] * H + tl.arange(0, H)[None, :]
    tl.store(P + offsets, p)
    tl.store(DS + offsets, ds)


@triton.jit
def _dq(
    KV: tl.tensor,
    ID: tl.tensor,
    DS: tl.tensor,
    DQ: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
) -> None:
    t = tl.program_id(0) // tl.cdiv(D, C)
    d = tl.program_id(0) % tl.cdiv(D, C) * C + tl.arange(0, C)
    h = tl.arange(0, H)
    acc = tl.full((H, C), 0.0, tl.float32)
    for i in range(K // B):
        slots = t * K + i * B + tl.arange(0, B)
        key = tl.load(ID + slots)
        x = tl.load(
            KV + tl.maximum(0, key)[:, None] * STRIDE + d[None, :], d[None, :] < D, 0.0
        )
        ds = tl.load(DS + slots[:, None] * H + h[None, :])
        acc = tl.dot(tl.trans(ds), x, acc)
    tl.store(DQ + (t * H + h)[:, None] * D + d[None, :], acc, d[None, :] < D)


@triton.jit
def _dkv(
    Q: tl.tensor,
    DO: tl.tensor,
    P: tl.tensor,
    DS: tl.tensor,
    Sources: tl.tensor,
    Counts: tl.tensor,
    Records: tl.tensor,
    T: tl.tensor,
    G: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    BASE: tl.constexpr,
    WRITE_K: tl.constexpr,
    WRITE_V: tl.constexpr,
) -> None:
    NC: tl.constexpr = (D - V if BASE == V and STRIDE == D else V) // C
    b = tl.program_id(0) // NC
    g = b // (G * K // B)
    start = b % (G * K // B) * B
    count = tl.load(Counts + g)
    if start < count:
        rows = b * B + tl.arange(0, B)
        cols = tl.program_id(0) % NC * C + tl.arange(0, C)
        acc = tl.full((B, C), 0.0, tl.float32)
        for i in tl.static_range(G * H // R):
            r = i * R + tl.arange(0, R)
            off = tl.load(Sources + rows[:, None] * G + r[None, :] // H)
            hi = tl.minimum(g * G * H + r, T * H - 1)
            inp = off * H + r[None, :] % H
            if WRITE_K:
                ds = tl.load(DS + inp, off >= 0, 0.0)
                q = tl.load(Q + hi[:, None] * D + BASE + cols[None, :])
                acc = tl.dot(ds, q, acc)
            if WRITE_V:
                p = tl.load(P + inp, off >= 0, 0.0)
                dy = tl.load(DO + hi[:, None] * V + cols[None, :])
                acc = tl.dot(p, dy, acc)
        tl.store(
            Records + rows[:, None].to(tl.int64) * STRIDE + BASE + cols[None, :],
            acc,
            (start + tl.arange(0, B)[:, None]) < count,
        )


def backward_chunk(
    q: Tensor,
    kv: Tensor,
    ids: Tensor,
    out: Tensor,
    lse: Tensor,
    dy: Tensor,
    scale: float,
    dq: Tensor,
    dkv: Tensor,
    meta: Meta,
) -> None:
    """Triton path for separate K/V and GPUs without tensor memory."""
    t, h, d = q.shape
    k, v, stride = ids.size(1), out.size(-1), kv.size(-1)
    n, group = meta.lookup.shape
    delta = torch.empty_like(lse)
    softmax_delta[(t * h // 8,)](out, dy, delta, v)
    probs = q.new_empty((t * k, h))
    ds = torch.empty_like(probs)
    _prob_grad[(t * k // 64,)](
        q,
        kv,
        ids,
        lse,
        dy,
        delta,
        probs,
        ds,
        scale,
        h,
        d,
        stride,
        v,
        k,
        64,
        num_warps=4,
        num_stages=1,
    )
    _dq[(t * triton.cdiv(d, 128),)](
        kv, ids, ds, dq, h, d, stride, k, 64, 128, num_warps=4, num_stages=2
    )
    records = dkv.new_empty((n, stride))
    # For a shared latent, add both contributions in the first V columns.
    # For separate keys and values each column receives just one product.
    for start, width, use_k, use_v in (
        (0, v, True, d == stride),
        (v, stride - v, d == stride, d != stride),
    ):
        if width:
            tile = min(128, width)
            _dkv[(n // 128 * (width // tile),)](
                q,
                dy,
                probs,
                ds,
                meta.lookup,
                meta.counts,
                records,
                t,
                group,
                h,
                d,
                stride,
                v,
                k,
                128,
                tile,
                min(64, group * h),
                start,
                use_k,
                use_v,
                num_warps=4,
                num_stages=1,
            )
    fold(meta, records, dkv)
