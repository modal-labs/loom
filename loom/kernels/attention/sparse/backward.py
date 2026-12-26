"""Grouped sparse attention gradients for shared latents and separate K/V.

Each group of nearby queries produces an FP32 record per distinct KV row.
The final reduction visits those records in group order, including when a
chunk needs more than one pass through the record buffer.
"""

from __future__ import annotations

import torch
import triton
from torch import Tensor
from torch.nn import functional as F

from ...triton_utils import next_power_of_2
from . import triton_backward
from .triton_reduce import Meta, fold, prepare

# Bound scratch independently of the length of a document. At 576 channels
# the record buffer takes at most 2.25 GiB. No host readback of group sizes.
_RECORDS = 1 << 20
_SLOTS = 1 << 22


def _sm100(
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
    from .sm100_dkv import grouped_dkv
    from .sm100_dq import prob_dq

    k = ids.size(1)
    probs = q.new_empty((len(q) * k, q.size(1)))
    ds = torch.empty_like(probs)
    prob_dq(q, kv, ids, lse, dy, out, scale, probs, ds, dq)
    n = len(meta.lookup)
    records = dkv.new_empty((min(n, _RECORDS), dkv.size(-1)))
    for start in range(0, n, len(records)):
        grouped_dkv(
            q, dy, probs, ds, meta.lookup, meta.masks, meta.starts, records, k, start
        )
        fold(meta, records, dkv, start)


def _heads(x: Tensor, start: int, size: int) -> Tensor:
    """Stage at most one chunk of heads. Padded heads have zero Q and dO."""
    part = x[:, start : start + size]
    if part.size(1) == size:
        return part.contiguous()
    return F.pad(part, (0, 0) * (x.ndim - 2) + (0, size - part.size(1)))


def backward(
    q: Tensor,
    kv: Tensor,
    ids: Tensor,
    out: Tensor,
    lse: Tensor,
    dy: Tensor,
    scale: float,
    *,
    unique: bool,
    use_tmem: bool,
    grad_sink: bool,
    sinks: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    t, h, _ = q.shape
    dq = torch.empty_like(q)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    dsink = torch.zeros_like(sinks) if grad_sink and sinks is not None else None
    group = 16 if use_tmem else 8
    slots = _SLOTS if use_tmem else _RECORDS
    k = triton.cdiv(ids.size(1), 256) * 256
    step = min(8192, slots // k) // group * group
    if not step:
        raise ValueError("A single group exceeds the sparse attention workspace")
    kernel = _sm100 if use_tmem else triton_backward.backward_chunk
    # Keep two 64-head panels in one dKV accumulation on Blackwell.
    tile = 128 if use_tmem else 64
    for start in range(0, t, step):
        rows = slice(start, start + step)
        length = len(q[rows])
        index = ids[rows]
        if length % group or index.size(1) != k:
            index = F.pad(index, (0, k - index.size(1), 0, -length % group), value=-1)
        meta = prepare(
            index, group, len(kv), block=256 if use_tmem else 0, unique=unique
        )
        # Reuse key ranks and masks for all head groups. The sequence of
        # FP32 additions is independent of the worker that owns a key.
        for head in range(0, h, tile):
            active = min(tile, h - head)
            size = (
                triton.cdiv(active, 16) * 16
                if use_tmem
                else max(16, next_power_of_2(active))
            )
            x = _heads(q[rows], head, size)
            y = _heads(out[rows], head, size)
            grad = _heads(dy[rows], head, size)
            norm = _heads(lse[rows], head, size)
            dx = dq[rows] if size == h else torch.empty_like(x)
            kernel(x, kv, index, y, norm, grad, scale, dx, dkv, meta)
            if size != h:
                dq[rows, head : head + active] = dx[:, :active]
            if dsink is not None and sinks is not None:
                delta = torch.empty_like(norm)
                triton_backward.softmax_delta[(length * size // 8,)](
                    y, grad, delta, y.size(-1)
                )
                section = slice(head, head + active)
                logits = sinks[section]
                prob = torch.where(
                    logits == -torch.inf, 0.0, torch.exp(logits - norm[:, :active])
                )
                dsink[section] -= (prob * delta[:, :active]).sum(0)
            del x, y, grad, norm, dx
        del meta
    return dq, dkv.to(q.dtype), dsink
