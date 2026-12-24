"""Blackwell CuTeDSL casts for ragged NVFP4 and MXFP8 expert rows."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from quack.rounding import cvt_f32x4_f8x4_rs, philox
from torch import Tensor

from .rounding import PHILOX_ROUNDS, RoundingDraws


@dsl_user_op
def approx_tanh(
    x: Float32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def divide(
    x: Float32,
    y: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def subrn(
    x: Float32,
    y: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0,$1,$2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def encode_pair(
    x: Float32,
    y: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b,$2,$1; cvt.u32.u8 $0,b; }",
            "=r,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def decode_pair(
    q: Int32,
    high: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    target = "h1" if high else "h0"
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [q.ir_value(loc=loc, ip=ip)],
            "{ .reg .b8 b; .reg .b32 d; .reg .b16 h0,h1; cvt.u8.u32 b,$1; cvt.rn.f16x2.e2m1x2 d,b; mov.b32 {h0,h1},d; cvt.f32.f16 $0,"
            + target
            + "; }",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def view(p: cute.Pointer, offset: Int64, n: c.Constexpr) -> cute.Tensor:
    return cute.make_tensor(p + offset, cute.make_layout(n))


@cute.jit
def loadvec(p: cute.Pointer, offset: Int64, n: c.Constexpr) -> cute.Tensor:
    frag = cute.make_rmem_tensor(n, p.dtype)
    cute.autovec_copy(view(p, offset, n), frag)
    return frag


@cute.jit
def expert_row(cu: cute.Pointer, row: Int32, experts: c.Constexpr) -> tuple:
    starts = view(cu, 0, experts + 1)
    expert = Int32(0)
    for bit in c.range_constexpr((experts - 1).bit_length() - 1, -1, -1):
        probe = min(expert + (1 << bit), experts - 1)
        expert = probe if starts[probe] <= row else expert
    start = starts[expert]
    return expert, (Int64(start) // 128 + expert) * 128 + row - start


@cute.jit
def sf_offset(pm: Int64, group: Int32, groups: c.Constexpr) -> Int64:
    # Physical CUTLASS scale tile [32, 4, 4], including the last partial K tile.
    return (
        (pm // 128 * cute.ceil_div(groups, 4) + group // 4) * 512
        + pm % 32 * 16
        + pm % 128 // 32 * 4
        + group % 4
    )


@cute.jit
def _nvfp4_scale_candidate(
    x: cute.Tensor, scale: Float32, decoder: Float32, outer: Float32
) -> tuple:
    sf = c.Float8E4M3FN(cute.arch.fmin(scale, 448.0))
    s = Float32(sf)
    inv = cute.arch.fmin(divide(Float32(1.0), s * decoder), 3.4028234663852886e38)
    q = cute.make_rmem_tensor(8, c.Uint8)
    err = cute.make_rmem_tensor(8, Float32)
    for j in c.range_constexpr(8):
        pair = encode_pair(x[j * 2] * inv, x[j * 2 + 1] * inv)
        q[j] = c.Uint8(pair)
        a = (decode_pair(pair, False) * s) * outer
        b = (decode_pair(pair, True) * s) * outer
        err[j] = cute.math.absf(subrn(a, x[j * 2])) + cute.math.absf(
            subrn(b, x[j * 2 + 1])
        )
    l0 = (err[0] + err[1]) + (err[2] + err[3])
    l1 = (err[4] + err[5]) + (err[6] + err[7])
    return q, sf, l0 + l1


@cute.jit
def load_activated_group(
    p: tuple, offset: Int64, activation: c.Constexpr, residual: c.Constexpr
) -> cute.Tensor:
    pre, gate, up, xout, _, _, _, _, _ = p
    if c.const_expr(activation is None):
        values = loadvec(xout, offset, 16)
    else:
        values = cute.make_rmem_tensor(16, c.BFloat16)
        pair = loadvec(pre, offset * 2, 32)
        if c.const_expr(residual):
            dg = loadvec(gate, offset, 16)
            du = loadvec(up, offset, 16)
        for i in c.range_constexpr(16):
            g, u = Float32(pair[2 * i]), Float32(pair[2 * i + 1])
            if c.const_expr(residual):
                g = Float32(c.BFloat16(g + Float32(dg[i])))
                u = Float32(c.BFloat16(u + Float32(du[i])))
            arg = g
            if c.const_expr(activation == "clipped_swiglu"):
                g = cute.arch.fmin(g, 7.0)
                arg = 1.702 * g
                u = cute.arch.fmax(-7.0, cute.arch.fmin(7.0, u)) + 1.0
            if c.const_expr(activation == "softcapped_swiglu"):
                g = 4.0 * approx_tanh(g * 0.25)
                u = 25.0 * approx_tanh(u * 0.04)
            sig = cute.arch.rcp_approx(
                1.0 + cute.math.exp2(-arg * 1.4426950408889634, fastmath=True)
            )
            values[i] = c.BFloat16((g * sig) * u)
        cute.autovec_copy(values, view(xout, offset, 16))
    return values


@cute.jit
def group_max(values: cute.Tensor) -> Float32:
    maximum = Float32(0.0)
    for i in c.range_constexpr(16):
        maximum = cute.arch.fmax(maximum, cute.math.absf(Float32(values[i])))
    return maximum


@cute.kernel
def _cast_nvfp4(
    p: tuple,
    width: c.Constexpr,
    experts: c.Constexpr,
    threads: c.Constexpr,
    activation: c.Constexpr,
    residual: c.Constexpr,
    has_expert_scale: c.Constexpr,
) -> None:
    _, _, _, xout, qout, sout, outerout, expert_sf, cu = p
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    groups = width // 16
    warps = threads // 32
    passes = cute.ceil_div(groups, threads)
    shared = SmemAllocator().allocate_tensor(
        Float32, cute.make_layout(warps), byte_alignment=4
    )
    values = cute.make_rmem_tensor(16, c.BFloat16)
    local_max = Float32(0.0)
    for step in c.range(passes, unroll_full=(passes == 1)):
        group = step * threads + tid
        if group < groups:
            offset = Int64(row) * width + group * 16
            values.store(load_activated_group(p, offset, activation, residual).load())
            local_max = cute.arch.fmax(local_max, group_max(values))
    warp_max = local_max
    for n in c.range_constexpr(5):
        warp_max = cute.arch.fmax(
            warp_max, cute.arch.shuffle_sync_bfly(warp_max, offset=1 << n)
        )
    if tid % 32 == 0:
        shared[tid // 32] = warp_max
    cute.arch.sync_threads()
    row_max = shared[0]
    for i in c.range_constexpr(1, warps):
        row_max = cute.arch.fmax(row_max, shared[i])
    # Four-Over-Six normalizes the activation row by 6 * 256.
    enc = cute.arch.fmin(divide(Float32(1536.0), row_max), 3.4028234663852886e38)
    dec = divide(Float32(1.0), enc)
    outer = row_max * (1.0 / 1536.0)
    expert, pm = expert_row(cu, row, experts)
    if tid == 0:
        multiplier = outer
        if c.const_expr(has_expert_scale):
            multiplier = outer * view(expert_sf, expert, 1)[0]
        view(outerout, row, 1)[0] = multiplier
    for step in c.range(passes, unroll_full=(passes == 1)):
        group = step * threads + tid
        if group < groups:
            offset = Int64(row) * width + group * 16
            if c.const_expr(passes > 1):
                # Wide rows reuse the BF16 activation once the whole row's scale is known.
                cute.autovec_copy(view(xout, offset, 16), values)
                maximum = group_max(values)
            else:
                maximum = local_max
            x = cute.make_rmem_tensor(16, Float32)
            x.store(values.load().to(Float32))
            q6, s6, e6 = _nvfp4_scale_candidate(
                x, maximum * (enc * (1.0 / 6)), dec, outer
            )
            q4, s4, e4 = _nvfp4_scale_candidate(x, maximum * (enc * 0.25), dec, outer)
            q = cute.make_rmem_tensor(8, c.Uint8)
            for j in c.range_constexpr(8):
                q[j] = q4[j] if e4 < e6 else q6[j]
            cute.autovec_copy(q, view(qout, offset // 2, 8))
            view(sout, sf_offset(pm, group, groups), 1)[0] = s4 if e4 < e6 else s6


@dsl_user_op
def packed_max(
    a: Int32,
    b: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.xorsign.abs.bf16x2 $0,$1,$2;",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def quant4(
    a: Int32,
    b: Int32,
    inv: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                a.ir_value(loc=loc, ip=ip),
                b.ir_value(loc=loc, ip=ip),
                inv.ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 a,b; .reg .b16 lo,hi; mul.rn.bf16x2 a,$1,$3; mul.rn.bf16x2 b,$2,$3; cvt.rn.satfinite.e4m3x2.bf16x2 lo,a; cvt.rn.satfinite.e4m3x2.bf16x2 hi,b; mov.b32 $0,{lo,hi}; }",
            "=r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


# Two-lane rowwise tiling and packed BF16 operations follow the design of
# NVIDIA Transformer Engine's quantize_mxfp8_g2r_rowwise_2lane.py.
# Loom's rounding threshold, ragged scale layout and weighted gather are retained.
@cute.kernel
def _cast_mxfp8(
    p: tuple,
    m: Int32,
    width: c.Constexpr,
    padded_width: c.Constexpr,
    experts: c.Constexpr,
    topk: c.Constexpr,
    stochastic: c.Constexpr,
    ceil_scale: c.Constexpr,
    v: c.Constexpr,
    tx: c.Constexpr,
    rows: c.Constexpr,
    stages: c.Constexpr,
) -> None:
    xout, qout, sout, cu, src, srcptr, wptr, key, stream_id = p
    if c.const_expr(stochastic):
        seed = view(key, 0, 1)[0] ^ c.Uint64(stream_id)
    tiles = cute.ceil_div(width, tx * v * stages)
    waves = cute.ceil_div(m, experts * rows)
    block, _, _ = cute.arch.block_idx()
    tile, rb, expert = block % tiles, (block // tiles) % waves, block // (tiles * waves)
    tid, _, _ = cute.arch.thread_idx()
    start = view(cu, expert, 1)[0]
    end = view(cu, expert + 1, 1)[0]
    first = rb * rows + tid // tx
    block_base = (Int64(start) // 128 + expert) * 128
    for local in c.range(first, end - start, waves * rows, unroll=1):
        row = start + local
        pm = block_base + local
        lane = tid % tx
        for st in c.range_constexpr(stages):
            col = tile * (tx * v * stages) + (st * tx + lane) * v
            out_idx = Int64(row) * padded_width + col
            # The padding branch can leave a warp divergent on the next row.
            # Both lanes of each 32-value group must agree on its scale.
            active = cute.arch.vote_ballot_sync(col < width)
            if col < width:
                idx = Int64(row) * width + col
                f = cute.make_rmem_tensor(v, c.BFloat16)
                if c.const_expr(topk > 0):
                    route = view(src, row, 1)[0]
                    f.fill(c.BFloat16(0))
                    if route >= 0:
                        rank = Int32(route >> 32)
                        slot = route & 0xFFFFFFFF
                        ptr = cute.make_ptr(
                            c.BFloat16,
                            view(srcptr, rank, 1)[0],
                            c.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        weights = cute.make_ptr(
                            Float32,
                            view(wptr, rank, 1)[0],
                            c.AddressSpace.gmem,
                            assumed_align=4,
                        )
                        weight = view(weights, slot, 1)[0]
                        vals = loadvec(ptr, Int64(slot // topk) * width + col, v)
                        for j in c.range_constexpr(v):
                            f[j] = c.BFloat16(Float32(vals[j]) * weight)
                    cute.autovec_copy(f, view(xout, idx, v))
                else:
                    cute.autovec_copy(view(xout, idx, v), f)
                fp = cute.recast_tensor(f, Int32)
                mx = fp[0]
                for j in c.range_constexpr(1, v // 2):
                    mx = packed_max(mx, fp[j])
                for j in c.range_constexpr((32 // v).bit_length() - 1):
                    mx = packed_max(
                        mx,
                        cute.arch.shuffle_sync_bfly(mx, offset=1 << j, mask=active),
                    )
                mag = max(mx & 0x7FFF, (mx >> 16) & 0x7FFF)
                e4m3_max_mantissa, overflow_mantissa = 96, 104
                threshold = (
                    e4m3_max_mantissa
                    if c.const_expr(stochastic or ceil_scale)
                    else overflow_mantissa
                )
                power = min(
                    127, max(-127, (mag >> 7) - 135 + Int32((mag & 127) > threshold))
                )
                if c.const_expr(ceil_scale):
                    power = max(-126, power) if mag != 0 else Int32(0)
                q = cute.make_rmem_tensor(v, c.Float8E4M3FN)
                qp = cute.recast_tensor(q, Int32)
                if c.const_expr(stochastic):
                    inv_scale = Int32((127 - power) << 23).bitcast(Float32)
                    # A lane owns 16 consecutive elements and consumes all four
                    # words in register order. The fused SwiGLU uses this order too.
                    counter = c.Uint64(idx // 16)
                    words = philox(counter, seed, n_rounds=PHILOX_ROUNDS)
                    for j in c.range_constexpr(v // 4):
                        qp[j] = cvt_f32x4_f8x4_rs(
                            Float32(f[j * 4]) * inv_scale,
                            Float32(f[j * 4 + 1]) * inv_scale,
                            Float32(f[j * 4 + 2]) * inv_scale,
                            Float32(f[j * 4 + 3]) * inv_scale,
                            words[j],
                            "e4m3",
                        )
                else:
                    inv = (127 - power) << 7
                    inv = inv | (inv << 16)
                    for j in c.range_constexpr(v // 4):
                        qp[j] = quant4(fp[2 * j], fp[2 * j + 1], inv)
                cute.autovec_copy(q, view(qout, out_idx, v))
                if lane % (32 // v) == 0:
                    view(sout, sf_offset(pm, col // 32, width // 32), 1)[0] = c.Uint8(
                        power + 127
                    )
            elif col < padded_width:
                zeros = cute.make_rmem_tensor(v, c.Float8E4M3FN)
                cute.recast_tensor(zeros, Int32).fill(Int32(0))
                cute.autovec_copy(zeros, view(qout, out_idx, v))


@cute.jit
def _launch_nvfp4(
    buffers: tuple,
    rows: Int32,
    width: c.Constexpr,
    experts: c.Constexpr,
    activation: c.Constexpr,
    residual: c.Constexpr,
    has_expert_scale: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    threads = min(256, cute.ceil_div(width // 16, 32) * 32)
    _cast_nvfp4(
        buffers, width, experts, threads, activation, residual, has_expert_scale
    ).launch(grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream)


@cute.jit
def _launch_mxfp8(
    buffers: tuple,
    m: Int32,
    width: c.Constexpr,
    padded_width: c.Constexpr,
    experts: c.Constexpr,
    topk: c.Constexpr,
    stochastic: c.Constexpr,
    ceil_scale: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    # Each warp covers 512 columns, with two lanes per MXFP8 block.
    values, lanes, rows = 16, 32, 4
    stages = min(9 if topk else 2, cute.ceil_div(width, lanes * values))
    tiles = cute.ceil_div(width, lanes * values * stages)
    waves = cute.ceil_div(m, experts * rows)
    _cast_mxfp8(
        buffers,
        m,
        width,
        padded_width,
        experts,
        topk,
        stochastic,
        ceil_scale,
        values,
        lanes,
        rows,
        stages,
    ).launch(
        grid=(tiles * waves * experts, 1, 1), block=(lanes * rows, 1, 1), stream=stream
    )


_DTYPES = {
    torch.bfloat16: c.BFloat16,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.uint64: c.Uint64,
    torch.uint8: c.Uint8,
    torch.float8_e4m3fn: c.Float8E4M3FN,
    torch.float32: Float32,
}


@lru_cache(maxsize=256)
def _compile(
    launcher: Callable,
    device: torch.device,
    signature: tuple[tuple[type[c.Numeric], int], ...],
    config: tuple,
) -> Callable:
    # Compile with placeholder addresses. Both row count and stream are runtime
    # arguments so changing routes or streams can reuse the same device code.
    with torch.cuda.device(device):
        pointers = tuple(
            make_ptr(dtype, 0, c.AddressSpace.gmem, assumed_align=align)
            if align
            else Int64(0)
            for dtype, align in signature
        )
        return cute.compile(launcher, pointers, Int32(1), *config, cuda.CUstream(0))


def _dispatch(
    launcher: Callable,
    x: Tensor,
    buffers: tuple[Tensor | int | None, ...],
    config: tuple,
) -> None:
    if not x.size(0):
        return
    signature = []
    pointers = []
    for tensor in buffers:
        if isinstance(tensor, int):
            # Stream IDs are runtime scalars so all layers share one compiled kernel.
            signature.append((Int64, 0))
            pointers.append(Int64(tensor))
            continue
        if tensor is None:
            dtype, address, alignment = c.Uint8, 0, 1
        else:
            if tensor.device != x.device or not tensor.is_contiguous():
                raise ValueError("Cast buffers must be contiguous on the same device")
            dtype = _DTYPES[tensor.dtype]
            address = tensor.data_ptr()
            alignment = (
                min(16, address & -address) if address else tensor.element_size()
            )
        signature.append((dtype, alignment))
        pointers.append(
            make_ptr(dtype, address, c.AddressSpace.gmem, assumed_align=alignment)
        )
    with torch.cuda.device(x.device):
        kernel = _compile(launcher, x.device, tuple(signature), config)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        kernel(tuple(pointers), Int32(x.size(0)), stream)


def _scale_buffer(x: Tensor, cu: Tensor, group_size: int) -> Tensor:
    if not x.is_cuda or x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("Expected a CUDA BF16 matrix")
    if (
        cu.ndim != 1
        or cu.numel() < 2
        or cu.dtype not in (torch.int32, torch.int64)
        or cu.device != x.device
    ):
        raise ValueError("Expected integer expert offsets on the input device")
    m, width = x.shape
    if width <= 0 or width % group_size:
        raise ValueError(f"Cast width must be a positive multiple of {group_size}")
    groups = width // group_size
    scales = torch.empty(
        (1, (m + 127) // 128 + cu.numel() - 2, (groups + 3) // 4, 32, 4, 4),
        device=x.device,
        dtype=torch.uint8,
    )
    if groups % 4:
        # GEMMs also load the unused K lanes of the final scale tile.
        scales.zero_()
    return scales


def cast_nvfp4_rows(
    x: Tensor,
    cu: Tensor,
    expert_scales: Tensor | None,
    *,
    gated: tuple[Tensor, Tensor | None, Tensor | None, str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode BF16 rows using Four-Over-Six, optionally fusing the gated activation."""
    scales = _scale_buffer(x, cu, 16).view(torch.float8_e4m3fn)
    rows, width = x.shape
    experts = cu.numel() - 1
    if expert_scales is not None and (
        expert_scales.numel() != experts or expert_scales.dtype != torch.float32
    ):
        raise ValueError("Expected one FP32 outer scale per expert")
    pre = gate = up = activation = None
    if gated is not None:
        from ..layers.moe_config import MoEActivation

        pre, gate, up, activation = gated
        activation = MoEActivation(activation).value
        if pre.shape != (rows, 2 * width) or pre.dtype != x.dtype:
            raise ValueError("Expected interleaved BF16 gate/up preactivations")
        if (gate is None) != (up is None) or any(
            t.shape != x.shape or t.dtype != x.dtype
            for t in (gate, up)
            if t is not None
        ):
            raise ValueError(
                "Expected a pair of BF16 LoRA residuals matching the activation"
            )
    q = torch.empty((rows, width // 2), device=x.device, dtype=torch.uint8)
    outer = torch.empty(rows, device=x.device, dtype=torch.float32)
    _dispatch(
        _launch_nvfp4,
        x,
        (pre, gate, up, x, q, scales, outer, expert_scales, cu),
        (width, experts, activation, gate is not None, expert_scales is not None),
    )
    return q.view(torch.float4_e2m1fn_x2), scales, outer


def cast_mxfp8_rows(
    x: Tensor,
    cu: Tensor,
    *,
    padded_width: int | None = None,
    gather: tuple[Tensor, Tensor, Tensor, int] | None = None,
    rounding: RoundingDraws | None = None,
    ceil_scale: bool = False,
) -> tuple[Tensor, Tensor]:
    """Encode BF16 rows, consuming one stochastic draw per element if supplied.

    A peer gather writes its BF16 gradients into x during the cast. For W4A8,
    zero-pad only the output codes to the end of the last 128-column scale tile.
    """
    scales = _scale_buffer(x, cu, 32)
    m, width = x.shape
    if padded_width is None:
        padded_width = width
    elif padded_width not in (width, (width + 127) // 128 * 128):
        raise ValueError("MXFP8 padding must end at the next 128-column boundary")
    src = data = weights = None
    topk = 0
    if gather is not None:
        data, weights, src, topk = gather
        if (
            topk <= 0
            or data.dtype != torch.int64
            or weights.dtype != torch.int64
            or data.ndim != 1
            or data.numel() == 0
            or data.shape != weights.shape
        ):
            raise ValueError(
                "Expected matching peer pointer tables and positive routing top-k"
            )
    if src is not None and (src.shape != (m,) or src.dtype != torch.int64):
        raise ValueError("Expected one int64 source slot per output row")
    q = torch.empty((m, padded_width), device=x.device, dtype=torch.float8_e4m3fn)
    key, stream_id = (
        rounding.kernel_args(x.numel(), x.device) if rounding is not None else (None, 0)
    )
    _dispatch(
        _launch_mxfp8,
        x,
        (x, q, scales, cu, src, data, weights, key, stream_id),
        (width, padded_width, cu.numel() - 1, topk, rounding is not None, ceil_scale),
    )
    return q, scales.view(torch.float8_e8m0fnu)
