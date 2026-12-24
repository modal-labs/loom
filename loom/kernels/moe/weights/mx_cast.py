"""Encode routed MXFP4 activations and transient MXFP8 transposes of MX weights."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from quack.blockscaled.operand import BlockScaledOperand
from torch import Tensor

from ...triton_utils import next_power_of_2
from .mx_adjoint import encode_mx_adjoint
from .mxfp8_training import _scale_index, _scales


@triton.jit
def _cast_mxfp4(
    X: tl.tensor,
    Cu: tl.tensor,
    Q: tl.tensor,
    S: tl.tensor,
    K: tl.constexpr,
    E: tl.constexpr,
    EX: tl.constexpr,
    TILE: tl.constexpr,
    RECORD_STRIDE: tl.constexpr = 0,
) -> None:
    pid = tl.program_id(0)
    row, block = pid // tl.cdiv(K, TILE), pid % tl.cdiv(K, TILE)
    col = block * TILE + tl.arange(0, TILE)
    values = tl.load(X + row.to(tl.int64) * K + col, col < K, 0)
    blocks = values.reshape(TILE // 32, 32)
    # BF16 magnitudes sort NaNs above infinity, so one reduction handles both.
    maximum = tl.max(blocks.to(tl.int16, bitcast=True) & 0x7FFF, 1).to(tl.int32)
    # MX floor scaling subtracts E2M1's largest normal exponent (2). Build
    # the exact reciprocal of the power of two, preserving the scale-0 clamp.
    scale = tl.where(maximum > 0x7F80, 255, tl.maximum(0, (maximum >> 7) - 2))
    inv = (tl.maximum(0, 254 - tl.maximum(scale, 1)) << 23).to(tl.float32, bitcast=True)
    even, odd = tl.split((blocks.to(tl.float32) * inv[:, None]).reshape(TILE // 2, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,$2,$1; cvt.u32.u8 $0,p; }",
        constraints="=r,f,f",
        args=[even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    pair = block * (TILE // 2) + tl.arange(0, TILE // 2)
    group = block * (TILE // 32) + tl.arange(0, TILE // 32)
    if RECORD_STRIDE:
        # Peer records keep a token's codes and scales together until dispatch.
        record = Q + row.to(tl.int64) * RECORD_STRIDE
        tl.store(record + pair, packed.to(tl.uint8), pair < K // 2)
        tl.store(record + K // 2 + group, scale, group < K // 32)
    else:
        experts = tl.arange(0, EX)
        starts = tl.load(Cu + experts, experts < E, 0x7FFFFFFF)
        owner = tl.sum((starts <= row).to(tl.int32), 0) - 1
        start = tl.load(Cu + owner)
        padded_row = (start // 128 + owner) * 128 + row - start
        tl.store(
            Q + row.to(tl.int64) * (K // 2) + pair, packed.to(tl.uint8), pair < K // 2
        )
        tl.store(
            S + _scale_index(padded_row, group, tl.cdiv(K, 128)), scale, group < K // 32
        )


def encode_mxfp4_rows(
    x: Tensor,
    q: Tensor,
    *,
    cu: Tensor | None = None,
    scales: Tensor | None = None,
    record_stride: int = 0,
) -> None:
    """Write BF16 rows into either peer records or ragged GEMM operands."""
    m, k = x.shape
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or not k or k % 32:
        raise ValueError("MXFP4 needs contiguous BF16 rows of complete 32-value blocks")
    if not record_stride and (cu is None or scales is None):
        raise ValueError("ragged MXFP4 needs expert offsets and a scale buffer")
    if not m:
        return
    experts = cu.numel() - 1 if cu is not None else 0
    # A single warp covers a full 2880-wide row without cross-warp reductions.
    tile = min(4096, next_power_of_2(k))
    with torch.cuda.device(x.device):
        _cast_mxfp4[(m * triton.cdiv(k, tile),)](
            x,
            cu,
            q,
            scales,
            k,
            experts,
            next_power_of_2(experts),
            tile,
            record_stride,
            num_warps=1,
        )


def cast_mxfp4_rows(x: Tensor, cu: Tensor) -> BlockScaledOperand:
    """Cast contiguous BF16 expert rows to ragged A4 with 1x32 E8M0 scales."""
    m, k = x.shape
    experts = cu.numel() - 1
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = _scales(
        (1, triton.cdiv(m, 128) + experts - 1, triton.cdiv(k, 128)), x.device
    )
    encode_mxfp4_rows(x, q, cu=cu, scales=scales)
    return BlockScaledOperand.from_parts(
        q.view(torch.float4_e2m1fn_x2), scales, "mxfp4"
    )


def requantize_mx_adjoint(
    weight: BlockScaledOperand, *, k: int, cu: Tensor | None = None
) -> BlockScaledOperand:
    """Decode and transpose to rowwise MXFP8, leaving empty groups unwritten."""
    e, _, n = weight.shape
    if cu is not None and (
        cu.shape != (e + 1,)
        or cu.dtype != torch.int32
        or cu.device != weight.qdata.device
        or not cu.is_contiguous()
    ):
        raise ValueError("expected contiguous int32 offsets for all experts")
    values = torch.empty(
        (e, k, n), device=weight.qdata.device, dtype=torch.float8_e4m3fn
    )
    scales = _scales((e, triton.cdiv(k, 128), triton.cdiv(n, 128)), values.device)
    encode_mx_adjoint(
        weight.qdata.mT.view(torch.uint8),
        weight.scale.view(torch.uint8),
        values,
        scales,
        cu,
        fp4=weight.format.elem_bits == 4,
    )
    return BlockScaledOperand.from_parts(values.mT, scales, "mxfp8_e4m3", quant_dim=-2)
