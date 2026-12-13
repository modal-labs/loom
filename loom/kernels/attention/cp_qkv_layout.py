"""Fuse the Q/K/V copies between token-major and peer-major layouts."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _copy_qkv(
    q: tl.tensor,
    k: tl.tensor,
    v: tl.tensor,
    wire: tl.tensor,
    SEQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    UNPACK: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    peer = tl.program_id(1).to(tl.int64)
    i = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    width: tl.constexpr = HQ + HK + HV
    row = wire + (peer * SEQ + token) * width + i
    qp = q + token * SQ + peer * HQ + i
    kp = k + token * SK + peer * HK + i - HQ
    vp = v + token * SV + peer * HV + i - HQ - HK
    if UNPACK:
        value = tl.load(row, mask=i < width, other=0)
        tl.store(qp, value, mask=i < HQ)
        tl.store(kp, value, mask=(i >= HQ) & (i < HQ + HK))
        tl.store(vp, value, mask=(i >= HQ + HK) & (i < width))
    else:
        qv = tl.load(qp, mask=i < HQ, other=0)
        kv = tl.load(kp, mask=(i >= HQ) & (i < HQ + HK), other=0)
        vv = tl.load(vp, mask=(i >= HQ + HK) & (i < width), other=0)
        tl.store(
            row, tl.where(i < HQ, qv, tl.where(i < HQ + HK, kv, vv)), mask=i < width
        )


def copy_qkv(
    qkv: tuple[Tensor, ...], wire: Tensor, world: int, *, unpack: bool
) -> None:
    q, k, v = qkv
    local = q.size(1)
    widths = tuple(t.size(2) // world * t.size(3) for t in qkv)
    block = 512
    with torch.cuda.device(q.device):
        _copy_qkv[(local, world, triton.cdiv(sum(widths), block))](
            q,
            k,
            v,
            wire,
            local,
            *widths,
            *(t.stride(1) for t in qkv),
            unpack,
            block,
        )
