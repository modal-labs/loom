"""Sparse attention with a shared latent or separate key and value channels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _forward(
    Q: tl.tensor,
    KV: tl.tensor,
    Indices: tl.tensor,
    Sinks: tl.tensor,
    Out: tl.tensor,
    LSE: tl.tensor,
    K: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    SEPARATE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # One CTA owns each query and head tile. Reduce keys in position order
    # with the same tile boundaries regardless of the packed sequence length.
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    qh = row * H + h
    d = tl.arange(0, V)
    q = tl.load(Q + qh[:, None] * D + d[None, :], h[:, None] < H, 0)
    if D > V:
        tail = V + tl.arange(0, D - V)
        q_tail = tl.load(Q + qh[:, None] * D + tail[None, :], h[:, None] < H, 0)
    peak = tl.full((HEADS,), -float("inf"), tl.float32)
    denom = tl.zeros((HEADS,), tl.float32)
    acc = tl.zeros((HEADS, V), tl.float32)
    for start in range(0, K, BLOCK):
        col = start + tl.arange(0, BLOCK)
        ids = tl.load(Indices + row * K + col, col < K, -1)
        valid = ids >= 0
        stride: tl.constexpr = 2 * D if SEPARATE else D
        base = KV + ids.to(tl.int64) * stride
        k = tl.load(base[:, None] + d[None, :], valid[:, None], 0)
        if SEPARATE:
            v = tl.load(base[:, None] + V + d[None, :], valid[:, None], 0)
        else:
            v = k
        scores = tl.dot(q, tl.trans(k))
        if D > V:
            k_tail = tl.load(base[:, None] + tail[None, :], valid[:, None], 0)
            scores = tl.dot(q_tail, tl.trans(k_tail), scores)
        logits = tl.where(valid[None, :], scores * LOG_SCALE, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        # An empty prefix has no finite maximum. Keep its weight zero
        # until the first valid key, including across entirely masked tiles.
        shift = tl.where(new_peak == -float("inf"), 0.0, new_peak)
        alpha = tl.exp2(peak - shift)
        p = tl.exp2(logits - shift[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
        peak = new_peak

    if Sinks is not None:
        sink_logit = tl.load(Sinks + h, h < H, -float("inf"))
        sink = sink_logit * 1.4426950408889634
        norm = tl.maximum(peak, sink)
        shift = tl.where(norm == -float("inf"), 0.0, norm)
        weight = tl.exp2(peak - shift)
        denom = denom * weight + tl.exp2(sink - shift)
        acc *= weight[:, None]
        peak = norm
    # With neither a key nor a sink, the output is zero and LSE is -inf.
    out = acc / tl.where(denom > 0, denom, 1.0)[:, None]
    logsum = (peak + tl.log2(denom)) * 0.6931471805599453
    if Sinks is not None:
        logsum = tl.where(weight == 0, sink_logit, logsum)
    tl.store(Out + qh[:, None] * V + d[None, :], out, h[:, None] < H)
    tl.store(LSE + qh, logsum, h < H)


def forward_lse(
    q: Tensor, kv: Tensor, ids: Tensor, sinks: Tensor | None, scale: float
) -> tuple[Tensor, Tensor]:
    """Return BF16 attention and FP32 log-normalizers for contiguous inputs.

    Shared latents use their first 512 channels as values. Separate [K,V]
    rows use the second half as values. Each ID is a valid row or -1.
    """
    t, h, d = q.shape
    separate = kv.size(-1) == 2 * d
    v = d if separate else 512
    out = q.new_empty((t, h, v))
    lse = q.new_empty((t, h), dtype=torch.float32)
    if t:
        heads = 16 if h <= 16 else 32
        _forward[(t, triton.cdiv(h, heads))](
            q,
            kv,
            ids,
            sinks,
            out,
            lse,
            ids.size(1),
            h,
            d,
            v,
            separate,
            scale * 1.4426950408889634,
            heads,
            64,
            num_stages=2,
            num_warps=4 if separate else 8,
            enable_fp_fusion=True,
        )
    return out, lse
