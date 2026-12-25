"""Fused block-scaled expert weight transpose and conversion to MXFP8."""

from __future__ import annotations

import cutlass as c
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute
from quack.blockscaled.operand import BlockScaledOperand, legacy_format_name
from quack.rounding import cvt_f32x4_f8x4_rs, philox
from torch import Tensor

from loom.numerics import DType

from ...blockscaled_cast import (
    _dispatch,
    loadvec,
    packed_max,
    packed_op,
    quant4,
    sf_offset,
    view,
)
from ...rounding import PHILOX_ROUNDS, RoundingDraws


def _decode_pair(q: Int32, scale: Int32, fmt: str, pair: int) -> Int32:
    if fmt == "mxfp8":
        halves = "{_,b}" if pair else "{b,_}"
        return packed_op(
            "{ .reg .b16 b; .reg .b32 x; mov.b32 "
            + halves
            + ",$1; cvt.rn.bf16x2.e4m3x2 x,b; mul.rn.bf16x2 $0,x,$2; }",
            q,
            scale,
        )
    # E2M1 times E4M3 is exact in BF16. Only MXFP4 canonicalizes minus zero.
    mul = (
        "mul.rn.bf16x2 $0,x,$2;"
        if fmt == "nvfp4"
        else "mov.b32 z,0; fma.rn.bf16x2 $0,x,$2,z;"
    )
    return packed_op(
        "{ .reg .b8 b; .reg .b32 x,z; cvt.u8.u32 b,$1; cvt.rn.bf16x2.e2m1x2 x,b; "
        + mul
        + " }",
        q >> (8 * pair),
        scale,
    )


def _scale_pair(mx: Int32) -> Int32:
    # BF16 magnitude plus 23 carries at mantissa > 104 (464).
    return packed_op(
        "{ .reg .b32 x; and.b32 x,$1,0x7fff7fff; add.u32 x,x,0x00170017;"
        " and.b32 x,x,0xff80ff80; .reg .b32 clamp; mov.b32 clamp,0x04000400; max.bf16x2 x,x,clamp;"
        " sub.u32 $0,x,0x04000400; }",
        mx,
    )


def _nan_flags(a: Int32, b: Int32, d: Int32, e: Int32) -> Int32:
    return packed_op(
        "{ .reg .b32 x,y; max.NaN.xorsign.abs.bf16x2 x,$1,$2;"
        " max.NaN.xorsign.abs.bf16x2 y,$3,$4;"
        " max.NaN.xorsign.abs.bf16x2 x,x,y; and.b32 x,x,0x7fff7fff;"
        " add.u32 x,x,0x007f007f; and.b32 x,x,0x80008000;"
        " shr.u32 $0,x,15; }",
        a,
        b,
        d,
        e,
    )


@cute.jit
def _store_rne(
    x: cute.Tensor,
    peak: Int32,
    out: cute.Pointer,
    osf: cute.Pointer,
    ptr: Int64,
    dst: Int64,
    n: c.Constexpr,
    lane: Int32,
    live: Int32,
    mx: c.Constexpr,
) -> None:
    power = _scale_pair(peak)
    inv = Int32(0x7F007F00) - power
    byte = (power >> 7) >> (lane * 16)
    if c.const_expr(mx):
        # Preserve MX NaN scale bytes and turn infinite coefficients into NaNs.
        mask = Int32(0)
        for i in c.range_constexpr(4):
            mask = mask | _nan_flags(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3])
        mask = mask | cute.arch.shuffle_sync_bfly(mask, offset=1, mask=live)
        byte = byte | -((mask >> (lane * 16)) & 1)
        for i in c.range_constexpr(16):
            x[i] = packed_op(
                "{ .reg .b32 z; mov.b32 z,0; fma.rn.bf16x2 $0,$1,z,$1; }", x[i]
            )
    view(osf, dst + lane * 16, 1)[0] = c.Uint8(byte)
    # PRMT transposes two E4M3 pairs into consecutive output rows.
    even = cute.make_rmem_tensor(4, Int32)
    odd = cute.make_rmem_tensor(4, Int32)
    for i in c.range_constexpr(4):
        y0 = quant4(x[i * 4], x[i * 4 + 1], inv)
        y1 = quant4(x[i * 4 + 2], x[i * 4 + 3], inv)
        even[i] = cute.arch.prmt(y0, y1, 0x6420)
        odd[i] = cute.arch.prmt(y0, y1, 0x7531)
    cute.autovec_copy(even, view(out, ptr, 4))
    cute.autovec_copy(odd, view(out, ptr + n // 4, 4))


@cute.jit
def _store_sr(
    x: cute.Tensor,
    peak: Int32,
    out: cute.Pointer,
    osf: cute.Pointer,
    ptr: Int64,
    dst: Int64,
    n: c.Constexpr,
    lane: Int32,
    outer: Float32,
    noise: cute.Tensor,
    pair: c.Constexpr,
) -> None:
    # SR sees the FP32 product before BF16 rounding and needs a finite
    # upper neighbor. Grow the scale above 448, not the RNE midpoint 464.
    values = cute.recast_tensor(x, c.BFloat16)
    for j in c.range_constexpr(2):
        mag = ((peak >> (16 * j)) & 0x7FFF) << 16
        maximum = mag.bitcast(Float32) * abs(outer)
        byte = max(0, ((maximum.bitcast(Int32) + 0x1FFFFF) >> 23) - 8)
        inv = Int32((254 - byte) << 23).bitcast(Float32)
        if lane == j:
            view(osf, dst + j * 16, 1)[0] = c.Uint8(byte)
        codes = cute.make_rmem_tensor(2, Int32)
        for i in c.range_constexpr(2):
            v = cute.make_rmem_tensor(4, Float32)
            for elem in c.range_constexpr(4):
                v[elem] = Float32(values[8 * i + 2 * elem + j]) * outer * inv
            codes[i] = cvt_f32x4_f8x4_rs(
                v[0], v[1], v[2], v[3], noise[8 * j + 4 * i + pair], "e4m3"
            )
        cute.autovec_copy(codes, view(out, ptr + j * (n // 4), 2))


@cute.kernel
def _cast_transpose(
    p: tuple,
    n: c.Constexpr,
    k: c.Constexpr,
    stride: c.Constexpr,
    fmt: c.Constexpr,
    has_cu: c.Constexpr,
    stochastic: c.Constexpr,
    home_experts: c.Constexpr,
    rows: c.Constexpr,
    group: c.Constexpr,
) -> None:
    q, sf, out, osf, cu, outer, key, stream_id = p
    kb, nb, e = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    active = Int32(1)
    if c.const_expr(has_cu):
        active = view(cu, e + 1, 1)[0] - view(cu, e, 1)[0]
    # A warp transposes 32x64. RNE uses 16x4 per thread, SR uses 8x8
    # so one thread consumes every word of its Philox counters.
    lanes = 32 // rows
    width = 64 // rows
    row_steps, lane_steps = rows.bit_length() - 1, lanes.bit_length() - 1
    col = kb * 256 + (tid // lanes) * width
    live = cute.arch.vote_ballot_sync(col < k)
    if (active != 0) & (col < k):
        lane = tid % lanes
        row = nb * 32 + lane * rows
        base = Int64(e) * cute.ceil_div(n, 128) * 512
        src = base * cute.ceil_div(k, group * 4) + sf_offset(
            row, col // group, k // group
        )
        dst = base * cute.ceil_div(k, 128) + sf_offset(col, nb, n // 32)
        if c.const_expr(fmt == "nvfp4"):
            factor = view(outer, e, 1)[0]
        if c.const_expr(stochastic):
            if c.const_expr(home_experts > 0):
                home = e % home_experts
                # CuTe loads the raw word as Int64. Philox only uses both halves of a Uint64.
                seed = c.Uint64(view(key, e, 1)[0])
            else:
                home = e
                seed = view(key, 0, 1)[0] ^ c.Uint64(stream_id)
            # The counter groups alternating K rows by parity and quartet.
            # Only the counter follows the original expert for a guest slot.
            noise = cute.make_rmem_tensor(16, c.Uint32)
            for h in c.range_constexpr(4):
                ctr = (
                    ((Int64(home) * (k // 8) + col // 8) * 2 + h // 2) * (n // 4)
                    + row // 4
                    + h % 2
                )
                rnd = philox(c.Uint64(ctr), seed, n_rounds=PHILOX_ROUNDS)
                for j in c.range_constexpr(4):
                    noise[h * 4 + j] = rnd[j]
        words = cute.make_rmem_tensor(rows, Int32)
        scale = cute.make_rmem_tensor(rows, Int32)
        for i in c.range_constexpr(rows):
            start = (Int64(e) * n + row + i) * stride
            if c.const_expr(fmt == "mxfp8"):
                words[i] = cute.recast_tensor(loadvec(q, start + col, 4), Int32)[0]
            elif c.const_expr(stochastic):
                words[i] = cute.recast_tensor(loadvec(q, start + col // 2, 4), Int32)[0]
            else:
                pair = loadvec(q, start + col // 2, 2)
                words[i] = Int32(cute.recast_tensor(pair, c.Uint16)[0])
            raw = view(sf, src + i * 16, 1)[0]
            if c.const_expr(fmt == "nvfp4"):
                s = (Float32(raw).bitcast(Int32) >> 16) & 0xFFFF
            else:
                # E8M0 byte 0 encodes 2**-127, a BF16 subnormal. Byte 255 is NaN.
                byte = Int32(raw) & 255
                s = max(byte << 7, 64)
                s = Int32(0x7FFF) if byte == 255 else s
            scale[i] = s | (s << 16)
        for j in c.range_constexpr(width // 2):
            x = cute.make_rmem_tensor(rows, Int32)
            peak = cute.make_rmem_tensor(rows, Int32)
            for i in c.range_constexpr(rows):
                x[i] = _decode_pair(words[i], scale[i], fmt, j)
            if c.const_expr(fmt == "nvfp4" and not stochastic):
                values = cute.recast_tensor(x, c.BFloat16)
                for i in c.range_constexpr(rows * 2):
                    values[i] = c.BFloat16(Float32(values[i]) * factor)
            for i in c.range_constexpr(rows):
                peak[i] = x[i]
            for step in c.range_constexpr(row_steps):
                for i in c.range_constexpr(rows >> (step + 1)):
                    peak[i] = packed_max(peak[2 * i], peak[2 * i + 1])
            mx = peak[0]
            for step in c.range_constexpr(lane_steps):
                mx = packed_max(
                    mx, cute.arch.shuffle_sync_bfly(mx, offset=1 << step, mask=live)
                )
            ptr = (Int64(e) * k + col + j * 2) * (n // 4) + row // 4
            if c.const_expr(stochastic):
                _store_sr(x, mx, out, osf, ptr, dst + j * 32, n, lane, factor, noise, j)
            else:
                _store_rne(
                    x, mx, out, osf, ptr, dst + j * 32, n, lane, live, fmt != "nvfp4"
                )


@cute.jit
def _launch(
    p: tuple,
    experts: Int32,
    n: c.Constexpr,
    k: c.Constexpr,
    stride: c.Constexpr,
    fmt: c.Constexpr,
    has_cu: c.Constexpr,
    stochastic: c.Constexpr,
    home_experts: c.Constexpr,
    rows: c.Constexpr,
    group: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _cast_transpose(
        p, n, k, stride, fmt, has_cu, stochastic, home_experts, rows, group
    ).launch(
        grid=(cute.ceil_div(k, 256), n // 32, experts), block=(128, 1, 1), stream=stream
    )


def cast_weight_transpose(
    weight: BlockScaledOperand,
    expert_scales: Tensor | None = None,
    *,
    k: int | None = None,
    cu: Tensor | None = None,
    rounding: RoundingDraws | None = None,
    replica_rounding: Tensor | None = None,
) -> BlockScaledOperand:
    """Cast a frozen MXFP4, MXFP8 or NVFP4 weight directly to its MXFP8 dX operand.

    k excludes TMA padding. If supplied, cu restricts the cast to active experts.
    NVFP4 can use stochastic rounding with a local key or per-slot owner keys.
    """
    fmt = legacy_format_name(weight.format)
    e, width, n = weight.shape
    k = width if k is None else k
    q = weight.qdata.mT.view(torch.uint8)
    device = q.device
    nv = fmt == DType.NVFP4
    group = 16 if nv else 32
    sf = weight.scale
    if (
        fmt not in (DType.MXFP4, DType.MXFP8, DType.NVFP4)
        or not q.is_cuda
        or min(e, n, k) <= 0
        or k % 32
        or n % 32
        or weight.quant_dim != -2
        or (width != k and (fmt != DType.MXFP4 or width != (k + 127) // 128 * 128))
        or sf.shape
        != (e, (n + 127) // 128, (k + 4 * group - 1) // (4 * group), 32, 4, 4)
    ):
        raise ValueError("invalid block-scaled expert weight or logical width")
    if nv != (expert_scales is not None) or (
        expert_scales is not None
        and (expert_scales.shape != (e,) or expert_scales.dtype != torch.float32)
    ):
        raise ValueError("only NVFP4 requires per-expert FP32 scales")
    if cu is not None and (cu.shape != (e + 1,) or cu.dtype != torch.int32):
        raise ValueError("expected contiguous int32 offsets for all experts")
    key, stream_id, home_experts = None, 0, 0
    if replica_rounding is not None:
        if (
            not nv
            or rounding is not None
            or e % 2
            or replica_rounding.shape != (e,)
            or replica_rounding.dtype != torch.uint64
        ):
            raise ValueError("expected one Philox key per home and guest slot")
        key, home_experts = replica_rounding, e // 2
    elif rounding is not None:
        if not nv:
            raise ValueError("only NVFP4 uses stochastic weight rounding")
        key, stream_id = rounding.kernel_args(e * k * n, device)
    if nv:
        stream = torch.cuda.current_stream(device)
        for tensor in (q, sf, expert_scales, replica_rounding):
            if tensor is not None:
                tensor.record_stream(stream)
    else:
        sf = sf.view(torch.uint8)
    out = torch.empty((e, k, n), device=device, dtype=torch.float8_e4m3fn)
    alloc = torch.zeros if k % 128 or n % 128 or cu is not None else torch.empty
    scales = alloc(
        (e, (k + 127) // 128, (n + 127) // 128, 32, 4, 4),
        device=device,
        dtype=torch.uint8,
    )
    _dispatch(
        _launch,
        q,
        (q, sf, out.view(torch.int32), scales, cu, expert_scales, key, stream_id),
        (
            n,
            k,
            q.size(-1),
            fmt,
            cu is not None,
            key is not None,
            home_experts,
            8 if key is not None else 16,
            group,
        ),
    )
    return BlockScaledOperand.from_parts(
        out.mT, scales.view(torch.float8_e8m0fnu), "mxfp8_e4m3", quant_dim=-2
    )
