"""Bidirectional MXFP8 casts for dense and grouped training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass as c
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute
from quack.rounding import cvt_f32x4_f8x4_rs, philox
from torch import Tensor

from ..rounding import PHILOX_ROUNDS, RoundingKey, RoundingStream
from .common import dispatch, packed_max, packed_op, quant4, sf_offset, view

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand


def operand(q: Tensor, s: Tensor, axis: int) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand

    return BlockScaledOperand.from_parts(
        q, s.view(torch.float8_e8m0fnu), "mxfp8_e4m3", quant_dim=axis
    )


def clean_pair(x: Int32) -> Int32:
    """Preserve signed zeros and map infinities to NaNs after reduction."""
    return packed_op("{ .reg .b32 z; mov.b32 z,0; fma.rn.bf16x2 $0,$1,z,$1; }", x)


@cute.jit
def mx_scale(peak: Int32, mantissa: c.Constexpr = 7) -> Int32:
    # ceil(log2(amax / 448)) in E8M0. Carry only above 448 / 256 = 1.75.
    # Reserve byte zero for all-zero blocks, keeping nonzero scales normal.
    carry = (1 << (mantissa - 2)) - 1
    return max(Int32(peak != 0), ((peak + carry) >> mantissa) - 8)


@cute.jit
def store_mxfp8(
    dst: cute.Pointer,
    offset: Int64,
    values: cute.Tensor,
    inverse: cute.Tensor,
    counter: Int64,
    seed: c.Uint64,
    sr: c.Constexpr,
) -> None:
    codes = cute.make_rmem_tensor(4, Int32)
    if c.const_expr(sr):
        words = philox(c.Uint64(counter), seed, n_rounds=PHILOX_ROUNDS)
        # E8M0 scaling is a power-of-two shift. Use packed BF16 operations
        # before the stochastic FP32-to-E4M3 conversion.
        scaled = cute.make_rmem_tensor(8, Int32)
        for j in c.range_constexpr(8):
            scaled[j] = packed_op("mul.rn.bf16x2 $0,$1,$2;", values[j], inverse[j])
        x = cute.recast_tensor(scaled, c.BFloat16)
        for j in c.range_constexpr(4):
            i = 4 * j
            codes[j] = cvt_f32x4_f8x4_rs(
                Float32(x[i]),
                Float32(x[i + 1]),
                Float32(x[i + 2]),
                Float32(x[i + 3]),
                words[j],
                "e4m3",
            )
    else:
        for j in c.range_constexpr(4):
            i = j * 2
            codes[j] = quant4(values[i], values[i + 1], inverse[i], inverse[i + 1])
    cute.autovec_copy(cute.recast_tensor(codes, c.Float8E4M3FN), view(dst, offset, 16))


@cute.kernel
def _cast_activation(
    p: tuple,
    m: Int32,
    config: c.Constexpr,
    lanes: c.Constexpr,
) -> None:
    k, sx, sy, experts, has_live, horizontal, vertical, sr = config
    x, cu, live_rows, qh, sh, qv, sv, key, stream_id = p
    block, _, _ = cute.arch.block_idx()
    lane, _, _ = cute.arch.thread_idx()
    # A warp covers 32 rows. Each lane loads 16 consecutive BF16 values
    # per pass, consuming all four words of a Philox counter.
    tiles = k // (16 * lanes)
    mb, kb = block // tiles, block % tiles
    group = lane // lanes
    step = 32 // lanes
    col = (kb * lanes + lane % lanes) * 16
    if c.const_expr(experts > 0):
        # Count expert starts in parallel. Each expert gets disjoint blocks
        # of 32 rows even when it has no tokens.
        expert = Int32(-1)
        for j in c.range_constexpr(cute.ceil_div(experts, 32)):
            idx = j * 32 + lane
            first = view(cu, min(idx, experts), 1)[0] // 32 + idx
            active = cute.arch.vote_ballot_sync((idx < experts) & (first <= mb))
            expert += Int32(cute.arch.popc(active))
        start, end = view(cu, expert, 1)[0], view(cu, expert + 1, 1)[0]
        first = start // 32 + expert
        local = (mb - first) * 32 + group
        row = start + local
        hrow = (Int64(start) // 128 + expert) * 128 + local
        vgroup = (first // 4 + expert) * 4 + mb - first
        vtiles = cute.ceil_div(m // 32 + experts, 4) + experts - 1
        # Exclude unused graph rows even if they contain nonzero bias.
        live = Int32(view(live_rows, 0, 1)[0]) if c.const_expr(has_live) else m
        limit = min(live, end)
        draws = live // 32 + experts
    else:
        row = mb * 32 + group
        end, limit = cute.ceil_div(m, 32) * 32, m
        hrow, vgroup, vtiles = Int64(row), mb, cute.ceil_div(m, 128)
        draws = cute.ceil_div(m, 32)
    # Dense casts assign Philox words in row-major order across a wider
    # tile. Grouped casts always use 32x32 tiles, including the dummy rows.
    width = 128 if c.const_expr(experts == 0 and k % 128 == 0) else 32
    counter = Int64(0)
    seed = c.Uint64(0)
    if c.const_expr(sr):
        counter = (
            Int64(mb) * 32 * k + col // width * 32 * width + group * width + col % width
        ) // 16
        seed = c.Uint64(view(key, 0, 1)[0]) ^ c.Uint64(stream_id)
    frag = cute.make_rmem_tensor(lanes * 16, c.BFloat16)
    frag.fill(c.BFloat16(0))
    for i in c.range_constexpr(lanes):
        if row + i * step < limit:
            off = Int64(row + i * step) * sx + col * sy
            if c.const_expr(sy == 1):
                cute.autovec_copy(view(x, off, 16), view(frag.iterator, i * 16, 16))
            else:
                for j in c.range_constexpr(16):
                    frag[i * 16 + j] = view(x, off + j * sy, 1)[0]
    fp = cute.recast_tensor(frag, Int32)
    clean = cute.make_rmem_tensor(lanes * 8, Int32)
    for i in c.range_constexpr(lanes * 8):
        clean[i] = clean_pair(fp[i])
    inv = cute.make_rmem_tensor(8, Int32)
    if c.const_expr(horizontal):
        for i in c.range_constexpr(lanes):
            peak = fp[i * 8]
            for j in c.range_constexpr(1, 8):
                peak = packed_max(peak, fp[i * 8 + j])
            peak = packed_max(peak, cute.arch.shuffle_sync_bfly(peak, offset=1))
            # Floating max ignores a NaN when only one half is NaN.
            peak = packed_max(peak, cute.arch.prmt(peak, peak, 0x1032))
            byte = mx_scale(peak & 0x7FFF)
            if row + i * step < end:
                if lane % 2 == 0:
                    off = sf_offset(hrow + i * step, col // 32, k // 32)
                    view(sh, off, 1)[0] = c.Uint8(byte)
                inv.fill(((254 - byte) << 7) * 0x10001)
                store_mxfp8(
                    qh,
                    Int64(row + i * step) * k + col,
                    view(clean.iterator, i * 8, 8),
                    inv,
                    counter + i * (step * width // 16),
                    seed,
                    sr,
                )
    if c.const_expr(vertical):
        scale_lo, scale_hi = Int32(0), Int32(0)
        for j in c.range_constexpr(8):
            peak = fp[j]
            for i in c.range_constexpr(1, lanes):
                peak = packed_max(peak, fp[8 * i + j])
            for bit in c.range_constexpr(lanes.bit_length() - 1, 5):
                peak = packed_max(
                    peak, cute.arch.shuffle_sync_bfly(peak, offset=1 << bit)
                )
            lo = mx_scale(peak & 0x7FFF)
            hi = mx_scale((peak >> 16) & 0x7FFF)
            inv[j] = ((254 - lo) << 7) | ((254 - hi) << 23)
            if group == j:
                scale_lo, scale_hi = lo, hi
        if group < 8:
            off = sf_offset(Int64(col + group * 2), vgroup, vtiles * 4)
            view(sv, off, 1)[0] = c.Uint8(scale_lo)
            view(sv, off + 16, 1)[0] = c.Uint8(scale_hi)
        if c.const_expr(horizontal):
            counter = counter + Int64(draws) * (32 * k // 16)
        for i in c.range_constexpr(lanes):
            store_mxfp8(
                qv,
                (Int64(mb) * 32 + group + i * step) * k + col,
                view(clean.iterator, i * 8, 8),
                inv,
                counter + i * (step * width // 16),
                seed,
                sr,
            )


@cute.jit
def _launch(
    p: tuple,
    m: Int32,
    config: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    k, experts = config[0], config[3]
    lanes = 4 if c.const_expr(k % 64 == 0) else 2
    blocks = m // 32 + experts if c.const_expr(experts > 0) else cute.ceil_div(m, 32)
    _cast_activation.set_name_prefix(
        f"loom_cast_activation_mxfp8_k{k}", keep_mangled_name=False
    )
    _cast_activation(p, m, config, lanes).launch(
        grid=(blocks * (k // (16 * lanes)), 1, 1),
        block=(32, 1, 1),
        stream=stream,
    )


def activation_parts(
    x: Tensor,
    cu: Tensor | None,
    horizontal: bool,
    vertical: bool,
    key: RoundingKey | None = None,
    live_rows: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Cast rows once for the 1×32 forward/dX and 32×1 dW operands."""
    m, k = x.shape
    e = 0 if cu is None else cu.numel() - 1
    blocks = m // 32 + e if e else (m + 31) // 32
    rows = m if e else blocks * 32
    extra = max(0, e - 1)
    tiles_k = (k + 127) // 128

    def buffers(count: int, sm: int, sk: int) -> tuple[Tensor, Tensor]:
        q = x.new_empty((count, k), dtype=torch.float8_e4m3fn)
        shape = (1, sm, sk) if e else (sm, sk)
        # A complete 512-byte atom can be loaded even at the matrix edge.
        allocate = torch.zeros if e or rows % 128 or k % 128 else torch.empty
        return q, allocate((*shape, 32, 4, 4), dtype=torch.uint8, device=x.device)

    qh, sh = (
        buffers(rows, (rows + 127) // 128 + extra, tiles_k)
        if horizontal
        else (None, None)
    )
    qv, sv = (
        buffers(blocks * 32, tiles_k, (blocks + 3) // 4 + extra)
        if vertical
        else (None, None)
    )
    stream = RoundingStream.EXPERT_DY if e else RoundingStream.LINEAR_DY
    state = key.draws(stream).kernel_args(x.device) if key is not None else (None, 0)
    # The launcher only needs a pointer. Use the original strides for dY views.
    src = x if x.is_contiguous() else x.as_strided((1,), (1,))
    config = (
        k,
        *x.stride(),
        e,
        live_rows is not None,
        horizontal,
        vertical,
        key is not None,
    )
    dispatch(_launch, x, (src, cu, live_rows, qh, sh, qv, sv, *state), config)
    return qh, sh, qv, sv
