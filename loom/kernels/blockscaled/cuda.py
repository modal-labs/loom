"""CuTeDSL conversions between dense and compact block-scaled matrices.

A thread group owns a destination scale and reads its values directly in
destination order. Transposition changes the source indices only.
"""

from __future__ import annotations

import cutlass as c
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute
from cutlass.memory import SmemAllocator
from quack.rounding import philox
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from ..rounding import PHILOX_ROUNDS, RoundingDraws
from .common import _dispatch, divide, view


@cute.jit
def _read(
    p: tuple, i: Int64, group: Int32, k: c.Constexpr, layout: c.Constexpr
) -> Float32:
    fmt, h, w, outer = layout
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
            offset = i // (k * h) * (k // w) + i % k // w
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
def _reduce_max(x: Float32, lane: Int32, lanes: c.Constexpr) -> Float32:
    for bit in c.range_constexpr(min(5, lanes.bit_length() - 1)):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=1 << bit))
    if c.const_expr(lanes > 32):
        smem = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(lanes // 32), byte_alignment=4
        )
        if lane % 32 == 0:
            smem[lane // 32] = x
        cute.arch.sync_threads()
        x = smem[0]
        for i in c.range_constexpr(1, lanes // 32):
            x = cute.arch.fmax(x, smem[i])
    return x


@cute.jit
def _scale(
    p: tuple,
    maximum: Float32,
    group: Int32,
    first: c.Boolean,
    fmt: c.Constexpr,
    sr: c.Constexpr,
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
        bits = maximum.bitcast(Int32)
        if c.const_expr(fmt == "mxfp8"):
            # Nearest-even accepts 464, whereas SR needs room for both neighbors.
            threshold = 0x600000 if c.const_expr(sr) else 0x680000
            byte = max(0, (bits >> 23) - 8 + Int32((bits & 0x7FFFFF) > threshold))
        else:
            byte = max(0, (bits >> 23) - 2)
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
    n: c.Constexpr,
    k: c.Constexpr,
    src: c.Constexpr,
    dst: c.Constexpr,
    transpose: c.Constexpr,
    sr: c.Constexpr,
    lanes: c.Constexpr,
    threads: c.Constexpr,
    vec: c.Constexpr,
) -> None:
    fmt, h, w = dst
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
            if c.const_expr(h == 1 and not transpose):
                i = base + valid * w + start + j
            else:
                r, s = row + start // w, col + start % w + j
                i = base + s * k + r if c.const_expr(transpose) else base + r * k + s
            x = _read(p, i, group, k, src)
            values[step * vec + j] = x
            maximum = cute.arch.fmax(maximum, cute.math.absf(x))
    if c.const_expr(fmt == "dense"):
        if tile < tiles:
            out = cute.make_rmem_tensor(vec, p[3].dtype)
            out.store(values.load().to(p[3].dtype))
            cute.autovec_copy(out, view(p[3], index * vec, vec))
    else:
        maximum = _reduce_max(maximum, lane, lanes)
        if c.const_expr(fmt == "peak"):
            if (tile < tiles) & (lane == 0):
                view(p[4], index, 1)[0] = maximum
        else:
            stored, divisor = _scale(
                p, maximum, group, (tile == 0) & (lane == 0), fmt, sr
            )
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


@cute.jit
def _launch(
    buffers: tuple,
    groups: Int32,
    n: c.Constexpr,
    k: c.Constexpr,
    src: c.Constexpr,
    dst: c.Constexpr,
    transpose: c.Constexpr,
    sr: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    fmt, h, w = dst
    vec = w if c.const_expr(fmt == "dense") else min(4, w)
    lanes = min(256, h * w // vec)
    threads = max(128, lanes)
    grid = groups * cute.ceil_div(n * k // (h * w), threads // lanes)
    _convert(buffers, n, k, src, dst, transpose, sr, lanes, threads, vec).launch(
        grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
    )


def convert(
    src: Tensor, dst: Tensor, transpose: bool, rounding: RoundingDraws | None
) -> None:
    n, k = src.shape[-2:]
    if isinstance(src, BlockScaledTensor):
        layout = (src.format.value, *src.block_shape, src.expert_scales is not None)
        inputs = (
            src.blocks.contiguous(),
            src.scales.contiguous(),
            src.expert_scales.contiguous() if src.expert_scales is not None else None,
        )
    else:
        layout = ("dense", 1, 1, False)
        inputs = (src.contiguous(), None, None)
    batch = src if src.ndim == 3 else inputs[0].unsqueeze(0)
    args = (n, k, layout)
    if isinstance(dst, BlockScaledTensor):
        target = (dst.format.value, *dst.block_shape)
        peak = None
        if dst.format == DType.NVFP4:
            # NVFP4 needs the whole matrix maximum. Reduce compact block maxima
            # so even a packed transpose never allocates a dense floating copy.
            maxima = torch.empty_like(dst.scales, dtype=torch.float32)
            _dispatch(
                _launch,
                batch,
                (*inputs, None, maxima, None, None, None, 0),
                (*args, ("peak", *dst.block_shape), transpose, False),
            )
            peak = maxima.amax((-2, -1))
        outputs = (dst.blocks.view(torch.uint8), dst.scales, peak, dst.expert_scales)
    else:
        target = ("dense", 1, 16 if k % 16 == 0 else 1)
        outputs = (dst, None, None, None)
    key = rounding.kernel_args(src.device) if rounding is not None else (None, 0)
    _dispatch(
        _launch,
        batch,
        (*inputs, *outputs, *key),
        (*args, target, transpose, rounding is not None),
    )
