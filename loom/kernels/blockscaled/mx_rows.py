"""Encode routed MX activations for local GEMMs and peer records."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64
from torch import Tensor

from .common import dispatch, loadvec, packed_max, packed_op, quant4, sf_offset, view
from .mxfp8 import clean_pair, mx_scale
from .rows import expert_row, scale_buffer


@cute.kernel
def _cast_mx(buffers: tuple, config: c.Constexpr, threads: c.Constexpr) -> None:
    x, cu, q, scales = buffers
    width, experts, record_stride, fp8, training = config
    row, tile, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    groups = width // 32
    group = tile * threads + tid
    if c.const_expr(record_stride):
        record = q + Int64(row) * record_stride
    else:
        _, pm = expert_row(cu, row, experts)
        record = q + Int64(row) * (width // 2)

    if group < groups:
        values = loadvec(x, Int64(row) * width + group * 32, 32)
        pairs = cute.recast_tensor(values, Int32)
        if c.const_expr(training):
            # Grouped training ignores NaNs for the max, then maps infinities
            # to NaNs before conversion.
            mx = pairs[0]
            for j in c.range_constexpr(1, 16):
                mx = packed_max(mx, pairs[j])
            peak = packed_max(mx, cute.arch.prmt(mx, mx, 0x1032)) & 0x7FFF
            for j in c.range_constexpr(16):
                pairs[j] = clean_pair(pairs[j])
        else:
            # Integer magnitudes sort BF16 NaNs above infinity.
            mx = pairs[0] & 0x7FFF7FFF
            for j in c.range_constexpr(1, 16):
                mx = packed_op("max.u16x2 $0,$1,$2;", mx, pairs[j] & 0x7FFF7FFF)
            peak = max(mx & 0x7FFF, mx >> 16)
        if c.const_expr(fp8):
            scale = mx_scale(peak)
            inv = ((254 - scale) << 7) * 0x10001
            codes = cute.make_rmem_tensor(8, Int32)
            for j in c.range_constexpr(8):
                codes[j] = quant4(pairs[j * 2], pairs[j * 2 + 1], inv)
        else:
            # Subtract E2M1's largest normal exponent, clamping the reciprocal.
            scale = Int32(255) if peak > 0x7F80 else max(0, (peak >> 7) - 2)
            inv = (max(0, 254 - max(scale, 1)) << 7) * 0x10001
            codes = cute.make_rmem_tensor(16, c.Uint8)
            for j in c.range_constexpr(16):
                codes[j] = c.Uint8(
                    packed_op(
                        "{ .reg .b8 p; .reg .b32 x; mul.rn.bf16x2 x,$1,$2;"
                        " cvt.rn.satfinite.e2m1x2.bf16x2 p,x; cvt.u32.u8 $0,p; }",
                        pairs[j],
                        inv,
                    )
                )
        payload = cute.recast_tensor(codes, c.Uint8)
        size = cute.size(payload)
        cute.autovec_copy(payload, view(record, group * size, size))
        if c.const_expr(record_stride):
            view(record, groups * size + group, 1)[0] = c.Uint8(scale)
        else:
            view(scales, sf_offset(pm, group, groups), 1)[0] = c.Uint8(scale)


@cute.jit
def _launch(
    buffers: tuple, rows: Int32, config: c.Constexpr, stream: cuda.CUstream
) -> None:
    width, _, record_stride, fp8, _ = config
    groups = width // 32
    threads = min(256, cute.ceil_div(groups, 32) * 32)
    fmt = "fp8" if c.const_expr(fp8) else "fp4"
    suffix = "_packed" if c.const_expr(record_stride) else ""
    _cast_mx.set_name_prefix(
        f"loom_cast_mx_{fmt}{suffix}_k{width}", keep_mangled_name=False
    )
    _cast_mx(buffers, config, threads).launch(
        grid=(rows, cute.ceil_div(groups, threads), 1),
        block=(threads, 1, 1),
        stream=stream,
    )


def pack_mx_rows(
    x: Tensor, records: Tensor, stride: int, *, fp8: bool, training: bool
) -> None:
    """Write peer records with the row's codes followed by one E8M0 per group."""
    config = (x.size(1), 0, stride, fp8, training)
    dispatch(_launch, x, (x, None, records, None), config)


def cast_mxfp4_rows(x: Tensor, cu: Tensor) -> tuple[Tensor, Tensor, None]:
    """Cast contiguous BF16 expert rows to ragged A4 with 1x32 E8M0 scales."""
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = scale_buffer(x, cu, 32)
    if k % 128 == 0:
        # Keep unused expert rows zero even on full K tiles.
        scales.zero_()
    config = (k, cu.numel() - 1, 0, False, False)
    dispatch(_launch, x, (x, cu, q, scales), config)
    return q.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e8m0fnu), None
