"""Blackwell CuTeDSL casts for ragged NVFP4 and MXFP8 expert rows."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from quack.rounding import convert_f32_frag
from torch import Tensor

from ..rounding import RoundingDraws
from .common import (
    approx_tanh,
    dispatch,
    divide,
    loadvec,
    packed_max,
    reduce_max,
    sf_offset,
    subrn,
    view,
)
from .mxfp8 import mx_scale, store_mxfp8


@cute.jit
def expert_row(cu: cute.Pointer, row: Int32, experts: c.Constexpr) -> tuple:
    starts = view(cu, 0, experts + 1)
    # Each expert adds a 128-row tile minus its starting offset in the
    # tile. This padding strictly increases, even across empty experts.
    lane = cute.arch.lane_idx()
    padding = Int32(0)
    for base in c.range(0, experts, 32, unroll_full=experts <= 256):
        probe = min(base + lane, experts - 1)
        start = starts[probe]
        padding = probe * 128 - (Int32(start) & 127) if start <= row else padding
    padding = Int32(cute.arch.warp_redux_sync(padding, "max"))
    return (padding + 127) // 128, Int64(row) + padding


@cute.jit
def _nvfp4_scale_candidate(
    x: cute.Tensor, scale: Float32, decoder: Float32, outer: Float32
) -> tuple:
    sf = c.Float8E4M3FN(cute.arch.fmin(scale, 448.0))
    s = Float32(sf)
    inv = cute.arch.fmin(divide(Float32(1.0), s * decoder), 3.4028234663852886e38)
    scaled = cute.make_rmem_tensor(16, Float32)
    scaled.store(x.load() * inv)
    codes = convert_f32_frag(scaled, c.Float4E2M1FN)
    decoded = codes.load().to(Float32)
    err = cute.make_rmem_tensor(8, Float32)
    for j in c.range_constexpr(8):
        a = (decoded[j * 2] * s) * outer
        b = (decoded[j * 2 + 1] * s) * outer
        err[j] = cute.math.absf(subrn(a, x[j * 2])) + cute.math.absf(
            subrn(b, x[j * 2 + 1])
        )
    l0 = (err[0] + err[1]) + (err[2] + err[3])
    l1 = (err[4] + err[5]) + (err[6] + err[7])
    return cute.recast_tensor(codes, c.Uint8), sf, l0 + l1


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
            if c.const_expr(activation == "clamped_swiglu"):
                g = cute.arch.fmin(g, 10.0)
                u = cute.arch.fmax(-10.0, cute.arch.fmin(10.0, u))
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
def _cast_nvfp4(p: tuple, config: c.Constexpr, threads: c.Constexpr) -> None:
    width, experts, activation, residual, has_expert_scale, record_stride = config
    _, _, _, xout, qout, sout, outerout, expert_sf, cu = p
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    groups = width // 16
    packed = record_stride > 0
    passes = cute.ceil_div(groups, threads)
    values = cute.make_rmem_tensor(16, c.BFloat16)
    local_max = Float32(0.0)
    for step in c.range(passes, unroll_full=(passes == 1)):
        group = step * threads + tid
        if group < groups:
            offset = Int64(row) * width + group * 16
            values.store(load_activated_group(p, offset, activation, residual).load())
            local_max = cute.arch.fmax(local_max, group_max(values))
    row_max = reduce_max(local_max, tid, threads)
    # Four-Over-Six normalizes the activation row by 6 * 256.
    enc = cute.arch.fmin(divide(Float32(1536.0), row_max), 3.4028234663852886e38)
    dec = divide(Float32(1.0), enc)
    outer = row_max * (1.0 / 1536.0)
    if c.const_expr(packed):
        # Each source token carries its own scales until the gather selects an expert.
        record = qout + Int64(row) * record_stride
        if tid == 0:
            words = cute.recast_ptr(record, dtype=Float32)
            view(words, record_stride // 4 - 1, 1)[0] = outer
    else:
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
            scale = s4 if e4 < e6 else s6
            if c.const_expr(packed):
                cute.autovec_copy(q, view(record, group * 8, 8))
                scales = cute.recast_ptr(record, dtype=c.Float8E4M3FN)
                view(scales, width // 2 + group, 1)[0] = scale
            else:
                cute.autovec_copy(q, view(qout, offset // 2, 8))
                view(sout, sf_offset(pm, group, groups), 1)[0] = scale


# Two-lane rowwise tiling and packed BF16 operations follow the design of
# NVIDIA Transformer Engine's quantize_mxfp8_g2r_rowwise_2lane.py.
# Loom's rounding threshold, ragged scale layout and weighted gather are retained.
@cute.kernel
def _cast_mxfp8(p: tuple, m: Int32, config: c.Constexpr, tiling: c.Constexpr) -> None:
    width, padded_width, experts, topk, stochastic = config
    v, tx, rows, stages = tiling
    xout, qout, sout, cu, src, srcptr, wptr, key, stream_id = p
    seed = c.Uint64(0)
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
                byte = mx_scale(mag)
                inv = cute.make_rmem_tensor(8, Int32)
                inv.fill(((254 - byte) << 7) * 0x10001)
                # The fused SwiGLU backward uses the same 16-value counter order.
                store_mxfp8(qout, out_idx, fp, inv, idx, seed, stochastic)
                if lane % 2 == 0:
                    view(sout, sf_offset(pm, col // 32, width // 32), 1)[0] = c.Uint8(
                        byte
                    )
            elif col < padded_width:
                zeros = cute.make_rmem_tensor(v, c.Float8E4M3FN)
                cute.recast_tensor(zeros, Int32).fill(Int32(0))
                cute.autovec_copy(zeros, view(qout, out_idx, v))


@cute.jit
def _launch_nvfp4(
    buffers: tuple,
    rows: Int32,
    config: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    width, record_stride = config[0], config[-1]
    threads = min(256, cute.ceil_div(width // 16, 32) * 32)
    suffix = "_packed" if c.const_expr(record_stride) else ""
    _cast_nvfp4.set_name_prefix(
        f"loom_cast_nvfp4_rows{suffix}_k{width}", keep_mangled_name=False
    )
    _cast_nvfp4(buffers, config, threads).launch(
        grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream
    )


@cute.jit
def _launch_mxfp8(
    buffers: tuple,
    m: Int32,
    config: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    # Each warp covers 512 columns, with two lanes per MXFP8 block.
    width, _, experts, topk, _ = config
    values, lanes, rows = 16, 32, 4
    stages = min(9 if topk else 2, cute.ceil_div(width, lanes * values))
    tiles = cute.ceil_div(width, lanes * values * stages)
    waves = cute.ceil_div(m, experts * rows)
    suffix = "_gather" if c.const_expr(topk) else ""
    _cast_mxfp8.set_name_prefix(
        f"loom_cast_mxfp8_rows{suffix}_k{width}", keep_mangled_name=False
    )
    _cast_mxfp8(buffers, m, config, (values, lanes, rows, stages)).launch(
        grid=(tiles * waves * experts, 1, 1), block=(lanes * rows, 1, 1), stream=stream
    )


def scale_buffer(x: Tensor, cu: Tensor, group_size: int) -> Tensor:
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


def pack_nvfp4_rows(x: Tensor, records: Tensor, record_stride: int) -> None:
    """Write codes, block scales and a trailing FP32 multiplier per peer record."""
    dispatch(
        _launch_nvfp4,
        x,
        (None, None, None, x, records, None, None, None, None),
        (x.size(1), 0, None, False, False, record_stride),
    )


def cast_nvfp4_rows(
    x: Tensor,
    cu: Tensor,
    expert_scales: Tensor | None,
    *,
    gated: tuple[Tensor, Tensor | None, Tensor | None, str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode BF16 rows using Four-Over-Six, optionally fusing the gated activation."""
    scales = scale_buffer(x, cu, 16).view(torch.float8_e4m3fn)
    rows, width = x.shape
    experts = cu.numel() - 1
    if expert_scales is not None and (
        expert_scales.numel() != experts or expert_scales.dtype != torch.float32
    ):
        raise ValueError("Expected one FP32 outer scale per expert")
    pre = gate = up = activation = None
    if gated is not None:
        from ...layers.moe_config import MoEActivation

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
    dispatch(
        _launch_nvfp4,
        x,
        (pre, gate, up, x, q, scales, outer, expert_scales, cu),
        (width, experts, activation, gate is not None, expert_scales is not None, 0),
    )
    return q.view(torch.float4_e2m1fn_x2), scales, outer


def cast_mxfp8_rows(
    x: Tensor,
    cu: Tensor,
    *,
    padded_width: int | None = None,
    gather: tuple[Tensor, Tensor, Tensor, int] | None = None,
    rounding: RoundingDraws | None = None,
) -> tuple[Tensor, Tensor]:
    """Encode BF16 rows, consuming one stochastic draw per element if supplied.

    A peer gather writes its BF16 gradients into x during the cast. For W4A8,
    zero-pad only the output codes to the end of the last 128-column scale tile.
    """
    scales = scale_buffer(x, cu, 32)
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
        rounding.kernel_args(x.device) if rounding is not None else (None, 0)
    )
    dispatch(
        _launch_mxfp8,
        x,
        (x, q, scales, cu, src, data, weights, key, stream_id),
        (width, padded_width, cu.numel() - 1, topk, rounding is not None),
    )
    return q, scales.view(torch.float8_e8m0fnu)
