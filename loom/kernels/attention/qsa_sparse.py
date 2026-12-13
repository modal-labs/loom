"""Gather selected Qwen attention groups directly for long contexts.

A row owns eight query heads sharing one KV head. In backward the transposed
routing gives each four-token group an exclusive owner, avoiding atomic adds.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx


@triton.jit
def _qsa_query(
    q: tl.tensor,
    k: tl.tensor,
    v: tl.tensor,
    ids: tl.tensor,
    out: tl.tensor,
    lse: tl.tensor,
    dout: tl.tensor,
    delta: tl.tensor,
    dq: tl.tensor,
    prefix: int,
    KV_HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    row, kv_head = pid // KV_HEADS, pid % KV_HEADS
    heads = tl.arange(0, 16)
    d = tl.arange(0, D)
    # Pad eight heads to the minimum tensor-core MMA extent.
    h = pid * 8 + heads
    qoff = h[:, None].to(tl.int64) * D + d[None, :]
    query = tl.load(q + qoff, heads[:, None] < 8, 0.0)
    acc = tl.full((16, D), 0.0, tl.float32)
    if dout is None:
        peak = tl.full((16,), -float("inf"), tl.float32)
        denom = tl.full((16,), 0.0, tl.float32)
    else:
        dy = tl.load(dout + qoff, heads[:, None] < 8, 0.0)
        y = tl.load(out + qoff, heads[:, None] < 8, 0.0)
        correction = tl.sum(dy.to(tl.float32) * y.to(tl.float32), 1)
        tl.store(delta + h, correction, heads < 8)
        logsum = tl.load(lse + h, heads < 8, 0.0)
    for start in range(0, GROUPS, TILE // 4):
        col = start + tl.arange(0, TILE) // 4
        group = tl.load(ids + row * GROUPS + col, col < GROUPS, -1)
        token = group * 4 + tl.arange(0, TILE) % 4
        valid = (token >= 0) & (token <= prefix + row)
        kv = (token[:, None] * KV_HEADS + kv_head) * D + d[None, :]
        key = tl.load(k + kv, valid[:, None], 0.0)
        value = tl.load(v + kv, valid[:, None], 0.0)
        dots = tl.dot(query, tl.trans(key)) * (1.4426950408889634 / 16)
        scores = tl.where(valid[None, :], dots, -float("inf"))
        if dout is None:
            new = tl.maximum(peak, tl.max(scores, 1))
            alpha = tl.exp2(peak - new)
            p = tl.exp2(scores - new[:, None])
            denom = denom * alpha + tl.sum(p, 1)
            acc = tl.dot(p.to(tl.bfloat16), value, acc * alpha[:, None])
            peak = new
        else:
            p = tl.exp2(scores - logsum[:, None])
            dp = tl.dot(dy, tl.trans(value))
            ds = (dp - correction[:, None]) * p * (1.0 / 16)
            acc = tl.dot(ds.to(tl.bfloat16), key, acc)
    if dout is None:
        tl.store(out + qoff, acc / denom[:, None], heads[:, None] < 8)
        tl.store(lse + h, peak + tl.log2(denom), heads < 8)
    else:
        tl.store(dq + qoff, acc, heads[:, None] < 8)


@triton.jit
def _qsa_kv_backward(
    q: tl.tensor,
    k: tl.tensor,
    v: tl.tensor,
    offsets: tl.tensor,
    rows: tl.tensor,
    lse: tl.tensor,
    dout: tl.tensor,
    delta: tl.tensor,
    dk: tl.tensor,
    dv: tl.tensor,
    keys: int,
    prefix: int,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    group, kv_head = pid // KV_HEADS, pid % KV_HEADS
    lo, hi = tl.load(offsets + group), tl.load(offsets + group + 1)
    d = tl.arange(0, D)
    t = tl.arange(0, 16)
    pos = group * 4 + t
    valid = (pos < keys) & (t < 4)
    kv = (pos[:, None] * KV_HEADS + kv_head) * D + d[None, :]
    key = tl.load(k + kv, valid[:, None], 0.0)
    value = tl.load(v + kv, valid[:, None], 0.0)
    grad_k = tl.full((16, D), 0.0, tl.float32)
    grad_v = tl.full((16, D), 0.0, tl.float32)
    # Sum each visitor's eight heads in a fixed order. Rows inside the
    # group's causal tail contribute only to their visible keys.
    for start in range(lo, hi, TILE // 8):
        j = start + tl.arange(0, TILE) // 8
        row = tl.load(rows + j, j < hi, 0)
        h = (row * KV_HEADS + kv_head) * 8 + tl.arange(0, TILE) % 8
        qoff = h[:, None].to(tl.int64) * D + d[None, :]
        query = tl.load(q + qoff)
        dy = tl.load(dout + qoff)
        correction = tl.load(delta + h)
        logsum = tl.load(lse + h)
        logits = tl.dot(key, tl.trans(query)) * (1.4426950408889634 / 16)
        live = (j[None, :] < hi) & (pos[:, None] <= prefix + row[None, :])
        p = tl.where(live, tl.exp2(logits - logsum[None, :]), 0.0)
        dp = tl.dot(value, tl.trans(dy))
        ds = (dp - correction[None, :]) * p * (1.0 / 16)
        grad_k = tl.dot(ds.to(tl.bfloat16), query, grad_k)
        grad_v = tl.dot(p.to(tl.bfloat16), dy, grad_v)
    tl.store(dk + kv, grad_k, valid[:, None])
    tl.store(dv + kv, grad_v, valid[:, None])


type _Context = FunctionCtx[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


class _SparseAttention(Function):
    @staticmethod
    def forward(ctx: _Context, q: Tensor, k: Tensor, v: Tensor, ids: Tensor) -> Tensor:
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32)
        _qsa_query[(q.size(0) * k.size(1),)](
            q,
            k,
            v,
            ids,
            out,
            lse,
            None,
            None,
            None,
            k.size(0) - q.size(0),
            k.size(1),
            ids.size(1),
            q.size(2),
            64,
            num_stages=2,
        )
        ctx.save_for_backward(q, k, v, ids, out, lse)
        return out

    @staticmethod
    def backward(ctx: _Context, dout: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
        q, k, v, ids, out, lse = ctx.saved_tensors
        dout = dout.contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)
        prefix = k.size(0) - q.size(0)
        _qsa_query[(q.size(0) * k.size(1),)](
            q,
            k,
            v,
            ids,
            out,
            lse,
            dout,
            delta,
            dq,
            prefix,
            k.size(1),
            ids.size(1),
            q.size(2),
            64,
            num_stages=2,
        )
        # Stable sorting transposes the selected groups into a CSR list of
        # query rows per group. The first offset skips all unused (-1) entries.
        groups = triton.cdiv(k.size(0), 4)
        boundaries = torch.arange(groups + 1, device=q.device, dtype=torch.int32)
        keys, permutation = torch.sort(ids.flatten(), stable=True)
        rows = permutation.int() // ids.size(1)
        offsets = torch.searchsorted(keys, boundaries, out_int32=True)
        _qsa_kv_backward[(groups * k.size(1),)](
            q,
            k,
            v,
            offsets,
            rows,
            lse,
            dout,
            delta,
            dk,
            dv,
            k.size(0),
            prefix,
            k.size(1),
            q.size(2),
            64,
            num_stages=2,
        )
        return dq, dk, dv, None


def sparse_attention(q: Tensor, k: Tensor, v: Tensor, ids: Tensor) -> Tensor:
    """Indexed BF16 attention on one document, with queries a suffix of KV."""
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert q.size(2) == k.size(2) == 256 and q.size(1) == 8 * k.size(1)
    assert k.shape == v.shape and ids.shape[0] == q.size(0)
    return _SparseAttention.apply(q.contiguous(), k.contiguous(), v.contiguous(), ids)
