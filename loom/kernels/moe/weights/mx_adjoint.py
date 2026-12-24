"""Transpose MXFP4 or MXFP8 expert weights into rowwise MXFP8 for input gradients."""

from __future__ import annotations

import cutlass as c
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from torch import Tensor

from ...blockscaled_cast import _dispatch, loadvec, packed_max, quant4, sf_offset, view


@dsl_user_op
def _decode_pair(
    q: Int32,
    s: Int32,
    hi: c.Constexpr,
    fp4: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    if fp4:
        # FMA with +0 normalizes the E2M1 negative zero to match checkpoint decoding.
        shift = "shr.u32 u,$1,8;" if hi else "mov.b32 u,$1;"
        code = (
            "{ .reg .b8 b; .reg .b32 u,x,z; "
            + shift
            + " cvt.u8.u32 b,u; cvt.rn.bf16x2.e2m1x2 x,b;"
            " mov.b32 z,0; fma.rn.bf16x2 $0,x,$2,z; }"
        )
    else:
        pair = "{_,b}" if hi else "{b,_}"
        code = (
            "{ .reg .b16 b; .reg .b32 x; mov.b32 "
            + pair
            + ",$1; cvt.rn.bf16x2.e4m3x2 x,b; mul.rn.bf16x2 $0,x,$2; }"
        )
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [q.ir_value(loc=loc, ip=ip), s.ir_value(loc=loc, ip=ip)],
            code,
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scale_pair(
    mx: Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    # BF16 magnitude plus 23 carries at mantissa > 104 (464).
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [mx.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 x; and.b32 x,$1,0x7fff7fff; add.u32 x,x,0x00170017;"
            " and.b32 x,x,0xff80ff80; .reg .b32 clamp; mov.b32 clamp,0x04000400; max.bf16x2 x,x,clamp;"
            " sub.u32 $0,x,0x04000400; }",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nan_flags(
    a: Int32,
    b: Int32,
    d: Int32,
    e: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip) for v in [a, b, d, e]],
            "{ .reg .b32 x,y; max.NaN.xorsign.abs.bf16x2 x,$1,$2;"
            " max.NaN.xorsign.abs.bf16x2 y,$3,$4;"
            " max.NaN.xorsign.abs.bf16x2 x,x,y; and.b32 x,x,0x7fff7fff;"
            " add.u32 x,x,0x007f007f; and.b32 x,x,0x80008000;"
            " shr.u32 $0,x,15; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean(
    v: Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 z; mov.b32 z,0; fma.rn.bf16x2 $0,$1,z,$1; }",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.kernel
def _requantize_mx_adjoint(
    p: tuple,
    n: c.Constexpr,
    k: c.Constexpr,
    stride: c.Constexpr,
    fp4: c.Constexpr,
    has_cu: c.Constexpr,
) -> None:
    q, sf, out, osf, cu = p
    kb, nb, e = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    active = Int32(1)
    if c.const_expr(has_cu):
        active = view(cu, e + 1, 1)[0] - view(cu, e, 1)[0]
    # One warp handles 32x64. Two adjacent lanes form a 32x4 block.
    # K can end halfway through a warp, always on a complete lane pair.
    col = kb * 256 + (tid // 2) * 4
    live = cute.arch.vote_ballot_sync(col < k)
    if (active != 0) & (col < k):
        row = nb * 32 + tid % 2 * 16
        base = Int64(e) * cute.ceil_div(n, 128) * cute.ceil_div(k, 128) * 512
        src = base + sf_offset(row, col // 32, k // 32)
        dst = base + sf_offset(col, nb, n // 32)
        words = cute.make_rmem_tensor(16, Int32)
        scale = cute.make_rmem_tensor(16, Int32)
        for i in c.range_constexpr(16):
            start = (Int64(e) * n + row + i) * stride
            if c.const_expr(fp4):
                pair = loadvec(q, start + col // 2, 2)
                words[i] = Int32(cute.recast_tensor(pair, c.Uint16)[0])
            else:
                words[i] = cute.recast_tensor(loadvec(q, start + col, 4), Int32)[0]
            # E8M0 byte 0 encodes 2**-127, a BF16 subnormal. Byte 255 is NaN.
            byte = Int32(view(sf, src + i * 16, 1)[0]) & 255
            s = max(byte << 7, 64)
            s = Int32(0x7FFF) if byte == 255 else s
            scale[i] = s | (s << 16)
        for j in c.range_constexpr(2):
            x = cute.make_rmem_tensor(16, Int32)
            peak = cute.make_rmem_tensor(16, Int32)
            for i in c.range_constexpr(16):
                x[i] = _decode_pair(words[i], scale[i], j, fp4)
                peak[i] = x[i]
            for step in c.range_constexpr(4):
                for i in c.range_constexpr(16 >> (step + 1)):
                    peak[i] = packed_max(peak[2 * i], peak[2 * i + 1])
            mx = packed_max(
                peak[0], cute.arch.shuffle_sync_bfly(peak[0], offset=1, mask=live)
            )
            power = _scale_pair(mx)
            inv = Int32(0x7F007F00) - power
            byte = (power >> 7) >> ((tid % 2) * 16)
            # Keep the finite maximum for the codes and set the scale to 255
            # if either lane saw a NaN. Match Triton's fma for BF16 infinities.
            mask = Int32(0)
            for i in c.range_constexpr(4):
                mask = mask | _nan_flags(
                    x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]
                )
            mask = mask | cute.arch.shuffle_sync_bfly(mask, offset=1, mask=live)
            byte = byte | -((mask >> ((tid % 2) * 16)) & 1)
            for i in c.range_constexpr(16):
                x[i] = _clean(x[i])
            view(osf, dst + (j * 2 + tid % 2) * 16, 1)[0] = c.Uint8(byte)
            # PRMT transposes two E4M3 pairs into consecutive output rows.
            even = cute.make_rmem_tensor(4, Int32)
            odd = cute.make_rmem_tensor(4, Int32)
            for i in c.range_constexpr(4):
                y0 = quant4(x[i * 4], x[i * 4 + 1], inv)
                y1 = quant4(x[i * 4 + 2], x[i * 4 + 3], inv)
                even[i] = cute.arch.prmt(y0, y1, 0x6420)
                odd[i] = cute.arch.prmt(y0, y1, 0x7531)
            ptr = (Int64(e) * k + col + j * 2) * (n // 4) + row // 4
            cute.autovec_copy(even, view(out, ptr, 4))
            cute.autovec_copy(odd, view(out, ptr + n // 4, 4))


@cute.jit
def _launch(
    p: tuple,
    experts: Int32,
    n: c.Constexpr,
    k: c.Constexpr,
    stride: c.Constexpr,
    fp4: c.Constexpr,
    has_cu: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _requantize_mx_adjoint(p, n, k, stride, fp4, has_cu).launch(
        grid=(cute.ceil_div(k, 256), n // 32, experts), block=(128, 1, 1), stream=stream
    )


def encode_mx_adjoint(
    q: Tensor, sf: Tensor, out: Tensor, scales: Tensor, cu: Tensor | None, *, fp4: bool
) -> None:
    """Write the active transposed groups, ignoring any padded input columns."""
    _, k, n = out.shape
    _dispatch(
        _launch,
        q,
        (q, sf, out.view(torch.int32), scales, cu),
        (n, k, q.size(-1), fp4, cu is not None),
    )
