from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_WIDTH = 128
_ROTARY = 64


@triton.jit
def _add_halves(x: tl.tensor, ROWS: tl.constexpr, HALF: tl.constexpr) -> tl.tensor:
    a, b = tl.split(tl.permute(x.reshape(ROWS, 2, HALF), (0, 2, 1)))
    return a + b


@triton.jit
def _lane_sum(x: tl.tensor, ROWS: tl.constexpr) -> tl.tensor:
    # SGLang adds its 32 warp lanes at distances 16, 8, 4, 2 and 1.
    for i in tl.static_range(5):
        x = _add_halves(x, ROWS, 16 >> i)
    return x


@triton.jit
def _quads(
    x: tl.tensor, ROWS: tl.constexpr
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    even, odd = tl.split(x.reshape(ROWS, 64, 2))
    a, c = tl.split(even.reshape(ROWS, 32, 2))
    b, d = tl.split(odd.reshape(ROWS, 32, 2))
    return a, b, c, d


@triton.jit
def _hadamard_128(x: tl.tensor, ROWS: tl.constexpr) -> tl.tensor:
    for _ in tl.static_range(7):
        a, b = tl.split(x.reshape(ROWS, 64, 2))
        x = tl.permute(tl.join(a + b, a - b), (0, 2, 1))
    return x.reshape(ROWS, 128) * (128.0**-0.5)


@triton.jit
def _quantize(
    X: tl.tensor,
    Table: tl.tensor,
    Out: tl.tensor,
    Scale: tl.tensor,
    Gamma: tl.tensor,
    Beta: tl.tensor,
    rows: int,
    HEADS: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
) -> None:
    KEYS: tl.constexpr = Gamma is not None
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = row < rows
    col = tl.arange(0, 128)
    x = tl.load(X + row[:, None] * 128 + col, valid[:, None], 0.0).to(tl.float32)
    if KEYS:
        a, b, c, d = _quads(x, ROWS)
        x = x - _lane_sum(a + b + c + d, ROWS) * (1.0 / 128)
        a, b, c, d = _quads(x, ROWS)
        squares = tl.fma(d, d, tl.fma(c, c, tl.fma(b, b, a * a)))
        variance = tl.fma(_lane_sum(squares, ROWS), 1.0 / 128, EPS)
        gamma = tl.load(Gamma + col).to(tl.float32)
        beta = tl.load(Beta + col).to(tl.float32)
        x = tl.fma(gamma[None, :], x * tl.rsqrt(variance), beta[None, :])

    pair = tl.arange(0, 64)
    rotary = valid[:, None] & (pair < 32)
    angle = Table + (row // HEADS)[:, None] * 64 + pair * 2
    cos = tl.load(angle, rotary, 1.0)
    sin = tl.load(angle + 1, rotary, 0.0)
    a, b = tl.split(x.reshape(ROWS, 64, 2))
    # Fuse the same one of each two products as SGLang's compiled kernels.
    x = tl.join(tl.fma(cos, a, -(sin * b)), tl.fma(sin, a, cos * b))

    x = _hadamard_128(x, ROWS)

    if KEYS:
        x = x.to(tl.bfloat16).to(tl.float32)
    scale = tl.div_rn(tl.maximum(tl.max(tl.abs(x), 1), 1.0e-4), 448.0)
    if KEYS:
        bits = scale.to(tl.int32, bitcast=True)
        scale = ((bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    codes = (x * tl.div_rn(1.0, scale)[:, None]).to(tl.float8e4nv)
    tl.store(Scale + row, scale, valid)
    tl.store(Out + row[:, None] * 128 + col, codes, valid[:, None])


def _apply(
    x: Tensor, table: Tensor, norm: tuple[Tensor, Tensor, float] | None
) -> tuple[Tensor, Tensor]:
    if (
        x.ndim < 2
        or x.size(-1) != _WIDTH
        or x.dtype != torch.bfloat16
        or table.ndim != 2
        or table.size(1) != _ROTARY
        or table.device != x.device
        or table.dtype != torch.float32
    ):
        raise ValueError("Expected 128 BF16 channels and an FP32 table for 64 of them")
    rows = x.numel() // _WIDTH
    heads = 1 if norm is not None else x.size(-2)
    if not heads or rows != table.size(0) * heads:
        raise ValueError("The rotary table needs one row per token")
    codes = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    if rows:
        gamma, beta, eps = norm or (None, None, 0.0)
        _quantize[(triton.cdiv(rows, 8),)](
            x.contiguous(),
            table.contiguous(),
            codes,
            scale,
            gamma,
            beta,
            rows,
            heads,
            eps,
            8,
            enable_fp_fusion=False,
        )
    return codes, scale


def pack_index_keys(codes: Tensor, scale: Tensor) -> Tensor:
    """Store [..., 128] E4M3 codes and power-of-two scales in [..., 65] BF16.

    Context parallelism can then gather index keys in one tensor with the KV.
    """
    dtype = torch.bfloat16
    return torch.cat((codes.view(dtype), scale[..., None].to(dtype)), -1)


def unpack_index_keys(keys: Tensor) -> tuple[Tensor, Tensor]:
    """Return contiguous [..., 128] E4M3 codes and their BF16 scales."""
    codes = keys[..., :-1].contiguous().view(torch.float8_e4m3fn)
    return codes, keys[..., -1]


@torch.no_grad()
def quantize_index_keys(
    x: Tensor, table: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> Tensor:
    """Normalize, rotate and mix [..., 128] keys, then round them to packed E4M3."""
    if any(t.shape != (_WIDTH,) or t.device != x.device for t in (weight, bias)):
        raise ValueError("Expected one normalization weight and bias per key channel")
    return pack_index_keys(
        *_apply(x, table, (weight.contiguous(), bias.contiguous(), eps))
    )


@torch.no_grad()
def quantize_index_queries(x: Tensor, table: Tensor) -> tuple[Tensor, Tensor]:
    """Return E4M3 codes of [tokens, heads, 128] queries and their FP32 scales."""
    return _apply(x, table, None)
