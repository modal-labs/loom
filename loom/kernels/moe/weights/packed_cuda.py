"""Single-pass BF16 expansion of rowwise block-scaled projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...mxfp8 import _decode_e8m0

if TYPE_CHECKING:
    from .packed import PackedWeight


@triton.jit
def _decode(
    V: tl.tensor,
    S: tl.tensor,
    Outer: tl.tensor,
    Out: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    Size: tl.tensor,
    FORMAT: tl.constexpr,
    B: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * B
    offset = tl.arange(0, B)
    i = base + offset
    mask = i < Size
    if FORMAT == "mxfp8":
        val = tl.load(V + i, mask).to(tl.float32)
    else:
        pair = base // 2 + tl.arange(0, B // 2)
        packed = tl.load(V + pair, pair < Size // 2, 0)
        code = tl.join(packed & 15, packed >> 4).reshape(B).to(tl.uint32)
        # E2M1 and FP32 have a bias difference of 126. The two subnormal
        # codes have magnitudes 0 and 0.5. Copy the sign bit, including -0.
        m = code & 7
        magnitude = tl.where(m < 2, m * (126 << 23), (126 << 23) + (m << 22))
        val = (magnitude | ((code & 8) << 28)).to(tl.float32, bitcast=True)
    if FORMAT == "nvfp4":
        scale = tl.load(S + base // 16 + offset // 16, mask).to(tl.float32)
        outer = tl.load(Outer + i // (N * K), mask, 0)
        decoded = (val * scale) * outer
    else:
        byte = tl.load(S + base // 32 + offset // 32, mask, 127).to(tl.int32)
        if FORMAT == "mxfp8":
            decoded = _decode_e8m0(byte, val)
        else:
            decoded = val * tl.exp2((byte - 127).to(tl.float32))
    tl.store(Out + i, decoded.to(tl.bfloat16), mask)


def decode_into(bank: PackedWeight, out: Tensor) -> None:
    _, n, k = bank.shape
    with torch.cuda.device(out.device):
        _decode[(triton.cdiv(out.numel(), 1024),)](
            bank.values.contiguous(),
            bank.block_scales.contiguous(),
            bank.expert_scales,
            out,
            n,
            k,
            out.numel(),
            bank.format.value,
            1024,
        )
