"""Inkling checkpoint decode and ragged, group-scaled activation encoders for Blackwell."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..blockscaled_cast import cast_mxfp8_rows as cast_mxfp8_rows
from ..blockscaled_cast import cast_nvfp4_rows as cast_nvfp4_rows

if TYPE_CHECKING:
    from .inkling_quant import InklingPackedWeight


@triton.jit
def _decode(
    V: tl.tensor,
    S: tl.tensor,
    Outer: tl.tensor,
    Out: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    Size: tl.tensor,
    NVFP4: tl.constexpr,
    B: tl.constexpr,
) -> None:
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    mask = i < Size
    if NVFP4:
        packed = tl.load(V + i // 2, mask, 0).to(tl.int32)
        code = (packed >> (4 * (i % 2))) & 15
        m = code & 7
        frac = (m & 1).to(tl.float32) * 0.5
        val = tl.where(
            m < 2, frac, (1.0 + frac) * tl.exp2(((m >> 1) - 1).to(tl.float32))
        )
        val = tl.where(code >= 8, -val, val)
        scale = tl.load(S + i // 16, mask).to(tl.float32)
        outer = tl.load(Outer + i // (N * K), mask, 0)
        decoded = (val * scale) * outer
    else:
        val = tl.load(V + i, mask).to(tl.float32)
        byte = tl.load(S + i // 32, mask, 127).to(tl.int32)
        # Build the power of two exactly, including 2**-127 (a subnormal FP32).
        exponent = tl.where(byte == 0, 0x00400000, byte << 23)
        scale = exponent.to(tl.float32, bitcast=True)
        decoded = tl.where(byte == 255, float("nan"), val * scale)
    tl.store(Out + i, decoded.to(tl.bfloat16), mask)


def decode_into(bank: InklingPackedWeight, out: Tensor) -> None:
    _, n, k = bank.shape
    nvfp4 = bank.expert_scales is not None
    with torch.cuda.device(out.device):
        _decode[(triton.cdiv(out.numel(), 1024),)](
            bank.values,
            bank.block_scales,
            bank.expert_scales if nvfp4 else bank.block_scales,
            out,
            n,
            k,
            out.numel(),
            nvfp4,
            1024,
        )


@triton.jit
def _nvfp4_candidate(
    x: tl.tensor,
    scale: tl.tensor,
    decoder: tl.tensor,
    outer: tl.tensor,
    GROUPS: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    sf = tl.minimum(scale, 448.0).to(tl.float8e4nv)
    s = sf.to(tl.float32)
    inv = tl.minimum(tl.div_rn(1.0, s * decoder), 3.4028234663852886e38)
    z = x * inv[:, None]
    even, odd = tl.split(tl.reshape(z, (GROUPS, 8, 2)))
    # E2M1 RNE pack/unpack in hardware. Store even lanes in the low nibble.
    pair, decoded = tl.inline_asm_elementwise(
        """{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $3, $2;
             cvt.u32.u8 $0, b; cvt.rn.f16x2.e2m1x2 $1, b; }""",
        constraints="=r,=r,f,f",
        args=[even, odd],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    even = (decoded & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    odd = (decoded >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    rounded = tl.reshape(tl.join(even, odd), (GROUPS, 16))
    error = tl.abs((rounded * s[:, None]) * outer - x)
    # Adjacent-pair reduction order and a strict tie break match the SGLang
    # Inkling reference. Fast math could flip near-tie decisions.
    e0, e1 = tl.split(tl.reshape(error, (GROUPS, 8, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 4, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 2, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 2)))
    return pair.to(tl.uint8), sf.to(tl.uint8, bitcast=True), e0 + e1


@triton.jit
def _rescale(
    G: tl.tensor, S: tl.tensor, Y: tl.tensor, N: tl.constexpr, TILE: tl.constexpr
) -> None:
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = row.to(tl.int64) * N + cols
    x = tl.load(G + offset, cols < N, 0)
    tl.store(Y + offset, (x * tl.load(S + row)).to(tl.bfloat16), cols < N)


def rescale_nvfp4_output(accumulator: Tensor, scales: Tensor) -> Tensor:
    m, n = accumulator.shape
    out = torch.empty((m, n), device=accumulator.device, dtype=torch.bfloat16)
    with torch.cuda.device(out.device):
        _rescale[(m, triton.cdiv(n, 1024))](accumulator, scales, out, n, 1024)
    return out
