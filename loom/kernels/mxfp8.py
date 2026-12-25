"""Shared MXFP8 casts, E8M0 scales and 32×32 training weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from .rounding import philox

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand


@triton.jit
def _decode_e8m0(code: tl.tensor, value: tl.tensor = None) -> tl.tensor:
    # Zero is 2**-127. Apply the reserved NaN code after any fused multiply.
    code = code.to(tl.int32)
    bits = tl.where(code == 0, 1 << 22, code << 23)
    scale = bits.to(tl.float32, bitcast=True)
    if value is not None:
        scale = value * scale
    return tl.where(code == 255, float("nan"), scale)


@triton.jit
def _pack_sr(
    x0: tl.tensor,
    x1: tl.tensor,
    x2: tl.tensor,
    x3: tl.tensor,
    state: tl.tuple,
    block: tl.tensor,
) -> tl.tensor:
    # One Philox block supplies four packed FP8 conversions on Blackwell.
    a, b, c, d = philox(state, block)
    words = tl.join(tl.join(a, c), tl.join(b, d)).reshape(x0.shape)
    return tl.inline_asm_elementwise(
        "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
        constraints="=r,f,f,f,f,r",
        args=[x0, x1, x2, x3, words],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _encode_sr(
    x: tl.tensor, state: tl.tuple, first: tl.tensor, BLOCK: tl.constexpr
) -> tl.tensor:
    pos = first + tl.arange(0, BLOCK // 16)
    even, odd = tl.split(x.reshape(BLOCK // 2, 2))
    x0, x2 = tl.split(even.reshape(BLOCK // 4, 2))
    x1, x3 = tl.split(odd.reshape(BLOCK // 4, 2))
    packed = _pack_sr(x0, x1, x2, x3, state, pos)
    return (
        (packed[:, None] >> (8 * tl.arange(0, 4)[None, :])).to(tl.uint8).reshape(BLOCK)
    )


@triton.jit
def _power(maximum: tl.tensor, STOCHASTIC: tl.constexpr = False) -> tl.tensor:
    # RNE maps 464 to 448. Stochastic rounding needs both neighbors finite.
    limit: tl.constexpr = 0x600000 if STOCHASTIC else 0x680000
    # Adding the complement carries into the exponent precisely when the
    # mantissa exceeds the limit. Even a carry from exponent 255 gives 121.
    magnitude = maximum.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    carry: tl.constexpr = 0x7FFFFF - limit
    exponent = ((magnitude + carry) >> 23).to(tl.int32)
    return tl.maximum(-127, exponent - 135)


@triton.jit
def _codes(
    x: tl.tensor, power: tl.tensor, state: tl.tuple = None, first: tl.tensor = 0
) -> tl.tensor:
    # _power bounds finite values within E4M3's rounding range. Build the
    # reciprocal E8M0 scale directly and propagate nonfinite inputs as NaN.
    inv = ((127 - power) << 23).to(tl.float32, bitcast=True)
    # IEEE fma(x, 0, x) preserves finite x, including signed zero, and
    # maps infinities to NaN. This step is shared by both orientations.
    clean = tl.fma(x, tl.full(x.shape, 0.0, tl.float32), x)
    v = clean * inv
    if state is not None:
        codes = _encode_sr(v, state, first, x.numel)
        return tl.reshape(codes, x.shape).to(tl.float8e4nv, bitcast=True)
    return v.to(tl.float8e4nv)


@triton.jit
def _scale_index(row: tl.tensor, group: tl.tensor, tiles_k: tl.tensor) -> tl.tensor:
    # Physical CUTLASS scale layout [m_tile, k_tile, 32, 4, 4].
    return (
        ((row.to(tl.int64) // 128) * tiles_k + group // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + group % 4
    )


def _operand(q: Tensor, s: Tensor, axis: int) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand

    return BlockScaledOperand.from_parts(
        q, s.view(torch.float8_e8m0fnu), "mxfp8_e4m3", quant_dim=axis
    )


def _scales(shape: tuple[int, ...], device: torch.device) -> Tensor:
    # A complete 512-byte atom can be loaded even at the matrix edge.
    return torch.zeros((*shape, 32, 4, 4), dtype=torch.uint8, device=device)


@triton.jit
def _cast_weight(
    W: tl.tensor,
    Q: tl.tensor,
    S: tl.tensor,
    ST: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    ADJOINT: tl.constexpr,
) -> None:
    kb, nb, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    ROWS: tl.constexpr = 2 if N % 64 == 0 else 1
    n = nb.to(tl.int64) * (32 * ROWS) + tl.arange(0, 32 * ROWS)
    k = kb.to(tl.int64) * 32 + tl.arange(0, 32)
    x = tl.load(W + expert * WS0 + n[:, None] * WS1 + k[None, :] * WS2).to(tl.float32)
    # Two adjacent output tiles share an address calculation and keep
    # separate 32x32 scales. The transpose sees the same logical tiles.
    row_max = tl.max(tl.abs(x), 1)
    p = _power(tl.max(row_max.reshape(ROWS, 32), 1))
    q = _codes(x.reshape(ROWS, 32, 32), p[:, None, None]).reshape(ROWS * 32, 32)
    tl.store(Q + expert * N * K + n[:, None] * K + k[None, :], q)
    sk = tl.cdiv(K, 128)
    sn = tl.cdiv(N, 128)
    sf_base = expert * sn * sk * 512
    scale = tl.broadcast_to(p[:, None], (ROWS, 32)).reshape(ROWS * 32)
    tl.store(S + sf_base + _scale_index(n, kb, sk), (scale + 127).to(tl.uint8))
    if ADJOINT:
        groups = nb * ROWS + tl.arange(0, ROWS)
        tl.store(
            ST + sf_base + _scale_index(k[:, None], groups[None, :], sn),
            (p[None, :] + 127).to(tl.uint8),
        )


def weight_layout(master: Tensor) -> list[tuple[tuple[int, ...], torch.dtype]]:
    e, n, k = master.shape
    scales = (e, triton.cdiv(n, 128), triton.cdiv(k, 128), 32, 4, 4)
    return [((e, n, k), torch.float8_e4m3fn), (scales, torch.uint8)]


def cast_weight(
    master: Tensor, *, adjoint: bool = False, out: list[Tensor] | None = None
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Quantize a dense or grouped master in 32×32 blocks.

    Forward and dX share codes. Only the blocked scale layout changes.
    """
    e, n, k = master.shape
    if out is None:
        out = [
            torch.empty(shape, dtype=dt, device=master.device)
            for shape, dt in weight_layout(master)
        ]
    q, sf = out
    if n % 128 or k % 128:
        sf.zero_()
    st = (
        _scales((e, triton.cdiv(k, 128), triton.cdiv(n, 128)), master.device)
        if adjoint
        else None
    )
    grid = (k // 32, n // (64 if n % 64 == 0 else 32), e)
    _cast_weight[grid](master, q, sf, st, n, k, *master.stride(), adjoint, num_warps=1)
    return q, sf, st
