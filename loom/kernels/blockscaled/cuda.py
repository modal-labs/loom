"""CuTeDSL conversions between dense and compact block-scaled matrices.

A thread group owns a destination scale and reads its values directly in
destination order. Transposition changes the source indices only.
"""

from __future__ import annotations

import cutlass as c
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute
from quack.rounding import philox
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from ..rounding import PHILOX_ROUNDS, RoundingDraws
from . import MXFP8Buffers
from .common import dispatch, divide, reduce_max, sf_offset, view
from .mxfp8 import mx_scale


@cute.jit
def _read(
    p: tuple,
    group: Int32,
    row: Int32,
    col: Int32,
    n: c.Constexpr,
    k: c.Constexpr,
    layout: c.Constexpr,
) -> Float32:
    fmt, h, w, outer = layout
    i = (Int64(group) * n + row) * k + col
    values, scales, experts = p[0], p[1], p[2]
    if c.const_expr(fmt == "dense"):
        value = Float32(view(values, i, 1)[0])
    else:
        if c.const_expr(fmt == "nvfp4" or fmt == "mxfp4"):
            pair = Int32(view(values, i // 2, 1)[0])
            code = pair >> (Int32(i % 2) * 4)
            # E2M1 and FP32 biases differ by 126. Copy the sign, including -0.
            m = code & 7
            mag = m * (126 << 23) if m < 2 else (126 << 23) + (m << 22)
            value = (mag | ((code & 8) << 28)).bitcast(Float32)
        else:
            value = Float32(view(values, i, 1)[0])
        if c.const_expr(h == 1):
            offset = i // w
        else:
            # A checkpoint may end in a partial 128×128 block.
            block = Int64(group) * cute.ceil_div(n, h) + row // h
            offset = block * cute.ceil_div(k, w) + col // w
        s = view(scales, offset, 1)[0]
        if c.const_expr(fmt == "mxfp8" or fmt == "mxfp4"):
            byte = Int32(s) & 0xFF
            bits = byte << 23 if byte > 0 else Int32(1 << 22)
            if c.const_expr(fmt == "mxfp8"):
                bits = Int32(0x7FC00000) if byte == 255 else bits
            value = value * bits.bitcast(Float32)
        else:
            value = value * Float32(s)
            if c.const_expr(outer):
                value = value * view(experts, group, 1)[0]
    return value


@cute.jit
def _scale(
    p: tuple,
    maximum: Float32,
    group: Int32,
    first: c.Boolean,
    fmt: c.Constexpr,
) -> tuple:
    if c.const_expr(fmt == "nvfp4"):
        peak = view(p[5], group, 1)[0]
        inv = divide(Float32(2688.0), peak) if peak > 0 else Float32(0)
        stored = c.Float8E4M3FN(
            cute.arch.fmin(448.0, divide(maximum, Float32(6)) * inv)
        )
        # The checkpoint multiplier must be exactly the one used for rounding.
        outer = divide(peak, Float32(2688.0))
        if first:
            view(p[6], group, 1)[0] = outer
        divisor = Float32(stored) * outer
    elif c.const_expr(fmt == "fp8_block"):
        stored = divide(maximum, Float32(448)) if maximum > 0 else Float32(1)
        divisor = stored
    else:
        if c.const_expr(fmt == "mxfp8"):
            byte = mx_scale(maximum.bitcast(Int32), 23)
        else:
            byte = max(0, (maximum.bitcast(Int32) >> 23) - 2)
        stored = c.Uint8(byte)
        divisor = Int32(byte << 23 if byte > 0 else 1 << 22).bitcast(Float32)
    return stored, divisor


@cute.jit
def _code(x: Float32, noise: Float32, fp4: c.Constexpr, sr: c.Constexpr) -> Int32:
    # Express the magnitude in units of the local ULP. At the subnormal
    # boundary spacing stays constant. Rounding carries into the next binade.
    mantissa, bias, sign = (1, 1, 3) if c.const_expr(fp4) else (3, 9, 7)
    limit = 6.0 if c.const_expr(fp4) else 448.0
    mag = cute.arch.fmin(cute.math.absf(x), limit)
    power = max(-bias, (mag.bitcast(Int32) >> 23) - 127 - mantissa)
    units = mag * Int32((127 - power) << 23).bitcast(Float32)
    lo = Int32(units)
    rem = units - Float32(lo)
    if c.const_expr(sr):
        up = Int32(rem > noise)
    else:
        up = Int32(rem > 0.5) | (Int32(rem == 0.5) & lo)
    return lo + up + ((power + bias) << mantissa) | (
        (x.bitcast(Int32) >> 31) & (1 << sign)
    )


@cute.jit
def _write(
    p: tuple,
    x: cute.Tensor,
    offset: Int64,
    divisor: Float32,
    fmt: c.Constexpr,
    sr: c.Constexpr,
    count: c.Constexpr,
) -> None:
    fp4 = fmt == "mxfp4" or fmt == "nvfp4"
    if c.const_expr(sr):
        seed = c.Uint64(view(p[7], 0, 1)[0]) ^ c.Uint64(p[8])
        words = philox(c.Uint64(offset // 4), c.Uint64(seed), n_rounds=PHILOX_ROUNDS)
    q = cute.make_rmem_tensor(count, Int32)
    for j in c.range_constexpr(count):
        noise = Float32(0)
        if c.const_expr(sr):
            word = words[j]
            if c.const_expr(count == 1):
                for t in c.range_constexpr(1, 4):
                    word = words[t] if offset % 4 == t else word
            noise = Float32(Int32(word >> c.Uint32(8))) * 2.0**-24
        z = divide(x[j], divisor) if divisor > 0 else x[j] * 0.0
        q[j] = _code(z, noise, fp4, sr)
    if c.const_expr(fp4):
        for j in c.range_constexpr(count // 2):
            view(p[3], offset // 2 + j, 1)[0] = c.Uint8(q[2 * j] | (q[2 * j + 1] << 4))
    else:
        for j in c.range_constexpr(count):
            view(p[3], offset + j, 1)[0] = c.Uint8(q[j])


@cute.kernel
def _convert(
    p: tuple,
    config: c.Constexpr,
    lanes: c.Constexpr,
    threads: c.Constexpr,
    vec: c.Constexpr,
) -> None:
    n, k, src, dst, transpose, sr = config
    fmt, h, w = dst[:3]
    width = n if c.const_expr(transpose) else k
    tiles = n * k // (h * w)
    ctas = cute.ceil_div(tiles, threads // lanes)
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    group, tile = bid // ctas, bid % ctas * (threads // lanes) + tid // lanes
    lane = tid % lanes
    base = Int64(group) * (n * k)
    index = Int64(group) * tiles + tile
    # A partial CTA repeats a valid read so all lanes participate in shuffles.
    valid = min(tile, tiles - 1)
    row, col = valid // (width // w) * h, valid % (width // w) * w
    steps = h * w // (lanes * vec)
    values = cute.make_rmem_tensor(steps * vec, Float32)
    maximum = Float32(0.0)
    for step in c.range_constexpr(steps):
        start = (step * lanes + lane) * vec
        for j in c.range_constexpr(vec):
            r, s = row + start // w, col + start % w + j
            if c.const_expr(transpose):
                r, s = s, r
            x = _read(p, group, r, s, n, k, src)
            values[step * vec + j] = x
            maximum = cute.arch.fmax(maximum, cute.math.absf(x))
    if c.const_expr(fmt == "dense"):
        if tile < tiles:
            out = cute.make_rmem_tensor(vec, p[3].dtype)
            out.store(values.load().to(p[3].dtype))
            offset = index * vec
            if c.const_expr(dst[3] != k):
                offset = (Int64(group) * n + row) * dst[3] + col
            cute.autovec_copy(out, view(p[3], offset, vec))
    else:
        maximum = reduce_max(maximum, lane, lanes)
        if c.const_expr(fmt == "peak"):
            if (tile < tiles) & (lane == 0):
                view(p[4], index, 1)[0] = maximum
        else:
            stored, divisor = _scale(p, maximum, group, (tile == 0) & (lane == 0), fmt)
            if tile < tiles:
                if lane == 0:
                    view(p[4], index, 1)[0] = stored
                for step in c.range_constexpr(steps):
                    start = (step * lanes + lane) * vec
                    offset = base + (row + start // w) * width + col + start % w
                    frag = cute.make_tensor(
                        values.iterator + step * vec, cute.make_layout(vec)
                    )
                    _write(p, frag, offset, divisor, fmt, sr, vec)


@cute.kernel
def _tiled_mxfp8(p: tuple, config: c.Constexpr) -> None:
    """A warp owns one 32×32 scale, whether stored compactly or in GEMM order."""
    x, q, scales, adjoint = p
    n, k, strides, native, both = config
    se, sn, sk = strides
    tile, _, e = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    tile = tile * 4 + tid // 32
    lane = tid % 32
    if tile < (n // 32) * (k // 32):
        rb, cb = tile // (k // 32), tile % (k // 32)
        row, col = rb * 32, cb * 32
        base = Int64(e) * se + row * sn + col * sk
        values = cute.make_rmem_tensor(32, x.dtype)
        # Transpose an 8x4 fragment in registers so both the read and
        # write use contiguous vectors even for a transposed master.
        if c.const_expr(sk == 1):
            for i in c.range_constexpr(4):
                off = base + (lane // 4 + 8 * i) * sn + lane % 4 * 8
                cute.autovec_copy(view(x, off, 8), view(values.iterator, i * 8, 8))
        else:
            height, width = 8, 4
            r, s = lane % width * height, lane // width * width
            for i in c.range_constexpr(width):
                off = base + r * sn + (s + i) * sk
                for j in c.range_constexpr(height):
                    values[j * width + i] = view(x, off + j * sn, 1)[0]
        v = values.load().to(Float32)
        mx = cute.math.absf(v).reduce(cute.ReductionOp.MAX, Float32(0), 0)
        peak = reduce_max(mx, lane, 32)
        byte = mx_scale(peak.bitcast(Int32), 23)
        inv = Int32((254 - byte) << 23).bitcast(Float32)
        codes = cute.make_rmem_tensor(32, c.Float8E4M3FN)
        codes.store(((v * 0.0 + v) * inv).to(c.Float8E4M3FN))
        dst = (Int64(e) * n + row) * k + col
        if c.const_expr(sk == 1):
            for i in c.range_constexpr(4):
                off = dst + (lane // 4 + 8 * i) * k + lane % 4 * 8
                cute.autovec_copy(view(codes.iterator, i * 8, 8), view(q, off, 8))
        else:
            for i in c.range_constexpr(height):
                off = dst + (r + i) * k + s
                cute.autovec_copy(
                    view(codes.iterator, i * width, width), view(q, off, width)
                )
        if c.const_expr(native):
            sf = Int64(e) * cute.ceil_div(n, 128) * cute.ceil_div(k, 128) * 512
            view(scales, sf + sf_offset(row + lane, cb, k // 32), 1)[0] = c.Uint8(byte)
            if c.const_expr(both):
                view(adjoint, sf + sf_offset(col + lane, rb, n // 32), 1)[0] = c.Uint8(
                    byte
                )
        elif lane == 0:
            view(scales, Int64(e) * (n * k // 1024) + tile, 1)[0] = c.Uint8(byte)


@cute.jit
def _launch_tiled(
    p: tuple, e: Int32, config: c.Constexpr, stream: cuda.CUstream
) -> None:
    n, k = config[:2]
    _tiled_mxfp8.set_name_prefix(f"loom_tiled_mxfp8_n{n}k{k}", keep_mangled_name=False)
    _tiled_mxfp8(p, config).launch(
        grid=(cute.ceil_div(n * k // 1024, 4), 1, e), block=(128, 1, 1), stream=stream
    )


@cute.jit
def _launch(
    buffers: tuple,
    groups: Int32,
    config: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    n, k, src, dst, transpose, _ = config
    fmt, h, w = dst[:3]
    vec = w if c.const_expr(fmt == "dense") else min(4, w)
    lanes = min(256, h * w // vec)
    threads = max(128, lanes)
    grid = groups * cute.ceil_div(n * k // (h * w), threads // lanes)
    suffix = "_transpose" if c.const_expr(transpose) else ""
    _convert.set_name_prefix(
        f"loom_convert{suffix}_{src[0]}_to_{fmt}_n{n}k{k}", keep_mangled_name=False
    )
    _convert(buffers, config, lanes, threads, vec).launch(
        grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
    )


def decode_fp8(values: Tensor, scales: Tensor, out: Tensor) -> None:
    fmt = DType.FP8_BLOCK
    if scales.dtype == torch.float8_e8m0fnu:
        scales, fmt = scales.view(torch.uint8), DType.MXFP8
    _decode_into((values, scales, None), out, (fmt.value, 128, 128, False))


def _decode_into(
    inputs: tuple[Tensor, Tensor, Tensor | None],
    dst: Tensor,
    layout: tuple,
) -> None:
    """Decode into regular rows, including paired gate/up output views."""
    n, k = dst.shape[-2:]
    stride = dst.stride(-2)
    if (
        stride < k
        or dst.stride(-1) != 1
        or (dst.ndim == 3 and dst.size(0) > 1 and dst.stride(0) != n * stride)
    ):
        raise ValueError("expected a regular grid of contiguous output rows")
    batch = inputs[0] if dst.ndim == 3 else inputs[0].unsqueeze(0)
    target = ("dense", 1, 16 if k % 16 == 0 and stride % 16 == 0 else 1, stride)
    out = dst.as_strided((1,), (1,))
    buffers = (*inputs, out, None, None, None, None, 0)
    dispatch(_launch, batch, buffers, (n, k, layout, target, False, False))


def convert(
    src: Tensor,
    dst: Tensor | MXFP8Buffers,
    transpose: bool,
    rounding: RoundingDraws | None,
) -> None:
    n, k = src.shape[-2:]
    if isinstance(src, BlockScaledTensor):
        if not isinstance(dst, Tensor):
            raise ValueError("native MXFP8 training requires a dense master")
        layout = (src.format.value, *src.block_shape, src.expert_scales is not None)
        inputs = (
            src.blocks.contiguous(),
            src.scales.contiguous(),
            src.expert_scales.contiguous() if src.expert_scales is not None else None,
        )
        if not isinstance(dst, BlockScaledTensor):
            if transpose:
                raise ValueError("dequantization preserves the matrix orientation")
            _decode_into(inputs, dst, layout)
            return
    elif isinstance(dst, MXFP8Buffers) or (
        isinstance(dst, BlockScaledTensor)
        and dst.block_shape == (32, 32)
        and rounding is None
    ):
        if transpose or rounding is not None:
            raise ValueError("expected a dense master and nearest rounding")
        master = src if src.ndim == 3 else src.unsqueeze(0)
        native = isinstance(dst, MXFP8Buffers)
        st = dst.adjoint_scales if isinstance(dst, MXFP8Buffers) else None
        config = (n, k, tuple(master.stride()), native, st is not None)
        buffers = (master.as_strided((1,), (1,)), dst.blocks, dst.scales, st)
        dispatch(_launch_tiled, master, buffers, config)
        return
    else:
        layout = ("dense", 1, 1, False)
        inputs = (src.contiguous(), None, None)
    assert isinstance(dst, BlockScaledTensor)
    batch = src if src.ndim == 3 else inputs[0].unsqueeze(0)
    args = (n, k, layout)
    target = (dst.format.value, *dst.block_shape)
    peak = None
    if dst.format == DType.NVFP4:
        # NVFP4 needs the whole matrix maximum. Reduce compact block maxima
        # so even a packed transpose never allocates a dense floating copy.
        maxima = torch.empty_like(dst.scales, dtype=torch.float32)
        dispatch(
            _launch,
            batch,
            (*inputs, None, maxima, None, None, None, 0),
            (*args, ("peak", *dst.block_shape), transpose, False),
        )
        peak = maxima.amax((-2, -1))
    outputs = (dst.blocks.view(torch.uint8), dst.scales, peak, dst.expert_scales)
    key = rounding.kernel_args(src.device) if rounding is not None else (None, 0)
    dispatch(
        _launch,
        batch,
        (*inputs, *outputs, *key),
        (*args, target, transpose, rounding is not None),
    )
