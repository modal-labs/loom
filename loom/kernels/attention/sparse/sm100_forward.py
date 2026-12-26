"""Sparse attention on Blackwell with a single CTA per query and 64-head group.

Eight warps stream the indexed 512-channel rows into shared memory.
For separate 256-channel K and V, QK and PV use opposite halves of each row.
For 576-wide latents, warps 9-10 stage the 64 additional rotary channels
separately to release them after QK.
Warp 8 schedules tensor cores while warps 4-7 perform the online softmax.
Each pair of softmax warps handles 32 heads.

The 512 TMEM columns hold the running output [0, 256), Q [256, 416)
and two partial score products [416, 480). No temporary global tensors
are needed. Output accumulation follows selector order, including holes.
"""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from flash_attn.cute.mma_sm100_desc import Major, make_instr_desc
from torch import Tensor

from loom.kernels.attention.qsa.sm100 import copy_16b, launch, tload, tstore, view

from .sm100 import before_sync, gather, kv_widths, load_tile, store_tile


@dsl_user_op
def _mma(
    dst: Int32,
    a: Int32,
    b: Int32,
    accumulate: Int32,
    pv: c.Constexpr,
    tail: c.Constexpr,
    panels: c.Constexpr = 8,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """A single 64x64 score tile or one 64x256 output stripe."""
    desc = make_instr_desc(
        c.BFloat16,
        c.BFloat16,
        Float32,
        64,
        256 if pv else 128,
        Major.K,
        Major.MN if pv else Major.K,
    )
    # SW128 with independent 64x64 BF16 panels. All offsets are in 16-byte
    # units. A transposed panel advances by 16 rows for each step in K.
    layout = 2 << 61 | 1 << 46 | 64 << 32
    lines = [
        "{ .reg .b64 a,b; .reg .b32 op; .reg .pred add;",
        f"mov.b32 op,{desc}; setp.ne.b32 add,$3,0;",
    ]
    steps = range(16, 18) if tail else range(4 if pv else 2 * panels)
    for k in steps:
        ad = layout | 1 << 16 | (k // 4 * 512 + k % 4 * 2)
        if pv:
            bd = layout | 512 << 16 | (k * 128)
            a_operand = "a"
            a_expr = f"cvt.u64.u32 a,$1; add.u64 a,a,{hex(ad)};"
        else:
            bd = (
                (layout | 1 << 16 | (k // 4 * 1024 + k % 4 * 2))
                if k < 16
                else (4 << 61 | 1 << 46 | 32 << 32 | 1 << 16 | (k % 2) * 2)
            )
            a_operand = f"[$1+{k * 8}]"
            a_expr = ""
        pred = "1" if k % 16 else "add"
        lines.extend(
            (
                a_expr,
                f"cvt.u64.u32 b,$2; add.u64 b,b,{hex(bd)};",
                f"tcgen05.mma.ws.cta_group::1.kind::f16 [$0],{a_operand},b,op,{pred},0;",
            )
        )
    lines.append("}")
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (dst, a, b, accumulate)],
        "\n".join(lines),
        "r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _publish_p(ptr: cute.Pointer, p: cute.Tensor, head: Int32, half: Int32) -> None:
    for i in c.range_constexpr(4):
        off = head * 64 + ((half * 4 + i) ^ (head & 7)) * 8
        cute.autovec_copy(view(p.iterator, Int32(i * 8), 8), view(ptr, off, 8))


@cute.jit
def _rescale(ptr: Int32, alpha: Float32, panels: c.Constexpr) -> None:
    for i in c.range_constexpr(panels):
        x = tload(ptr + i * 32, 32)
        cute.arch.fence_view_async_tmem_op("load")
        frag = cute.make_rmem_tensor(32, Float32)
        for j in c.range_constexpr(32):
            frag[j] = x[j] * alpha
        tstore(ptr + i * 32, cute.recast_tensor(frag, Int32))
        cute.arch.fence_view_async_tmem_op("store")


@dsl_user_op
def _stage_q(
    dst: Int32,
    src: Int32,
    panels: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Pair adjacent SW128 panels to fill the two 64-lane halves of TMEM."""
    # Each copy moves 16 BF16 channels for 128 rows. In units of 16 B
    # a pair of 64x64 panels occupies 1024 slots.
    layout = 2 << 61 | 1 << 46 | 64 << 32 | 1 << 16
    for i in range(2 * panels):
        desc = layout | (i // 4 * 1024 + i % 4 * 2)
        llvm.inline_asm(
            None,
            [(dst + i * 8).ir_value(), src.ir_value()],
            "{ .reg .b64 sm; cvt.u64.u32 sm,$1; "
            f"add.u64 sm,sm,{hex(desc)}; "
            "tcgen05.cp.cta_group::1.128x256b [$0], sm; }",
            "r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )


@cute.kernel
def _kernel(
    buf: tuple,
    atom: cute.CopyAtom,
    q_atom: cute.CopyAtom,
    writer: cute.CopyAtom,
    width: Int32,
    heads: c.Constexpr,
    dim: c.Constexpr,
    full_tiles: c.Constexpr,
    logscale: c.Constexpr,
) -> None:
    q, kv, ids, sinks, _, lse = buf
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    # Schedule groups of the same query together so neighboring CTAs
    # fetch the same sparse KV rows while they are still in cache.
    block, _, _ = cute.arch.block_idx()
    groups = (heads + 63) // 64
    row, group = block // groups, block % groups
    q0 = row * heads + group * 64
    # A separate token dimension lets TMA zero-fill Q and discard O stores
    # beyond the last head, without reading or overwriting the next token.
    tile_row = group * 64 if c.const_expr(heads % 64) else q0
    batch = row if c.const_expr(heads % 64) else None
    extra_warps = 2 if c.const_expr(dim > 512) else 0
    # Each panel holds 64 channels. Separate KV shares the gather layout
    # with 512-wide MLA, but uses panels 0-3 for keys and 4-7 for values.
    panels = 4 if c.const_expr(dim == 256) else 8
    value_offset = 2048 if c.const_expr(dim == 256) else 0  # 16-byte units
    alloc = SmemAllocator()
    # Three KV stages, the optional rotary stage, P and scratch.
    tail_size = 64 * (dim - 512) if c.const_expr(dim > 512) else 0
    sk = alloc.allocate_array(
        c.BFloat16, 3 * 32768 + tail_size + 4096, byte_alignment=1024
    )
    rope = sk + 3 * 32768
    sp = rope + tail_size
    scratch = alloc.allocate_array(Float32, 4096, byte_alignment=16)
    peer = cute.make_tensor(alloc.allocate_array(Float32, 128), cute.make_layout(128))
    bars = alloc.allocate_array(Int64, 14)
    full, consumed = bars, bars + 3
    scores, read, prob = bars + 6, bars + 7, bars + 8
    tail, free, rope_ready = bars + 9, bars + 10, bars + 11
    q_full, q_release = bars + 12, bars + 13
    q_stage = sk + 2 * 32768
    tptr = alloc.allocate_array(Int32)
    stop = cute.make_tensor(alloc.allocate_array(Int32, 8), cute.make_layout(8))
    # Two warps cover the last tile when at most 32 heads remain. Zero
    # the unused P rows once because PV still consumes the whole tile.
    consumers = Int32(128)
    if c.const_expr(0 < heads % 64 <= 32):
        if group == heads // 64:
            consumers = Int32(64)
            if warp < 8:
                zeros = cute.make_rmem_tensor(8, c.BFloat16)
                zeros.fill(0)
                cute.autovec_copy(zeros, view(sp, 2048 + tid * 8, 8))
                cute.arch.fence_view_async_shared()
    if warp < 8:
        # A live final slot rules out fully masked trailing tiles. Otherwise
        # scan the row so that holes before the last live tile are harmless.
        last = (width - 1) // 64
        if view(ids, row * width + width - 1, 1)[0] < 0:
            last = Int32(0)
            for i in c.range((width + 255) // 256, unroll=8):
                n = i * 256 + tid
                active = view(ids, row * width + min(n, width - 1), 1)[0] >= 0
                if cute.arch.vote_any_sync((n < width) & active):
                    last = i * 4 + warp // 2
        with cute.arch.elect_one():
            stop[warp] = last
    if tid == 0:
        cute.arch.mbarrier_init(q_full, 1)
        cute.arch.mbarrier_init(q_release, 1)
        for i in c.range_constexpr(3):
            cute.arch.mbarrier_init(full + i, 8)
            cute.arch.mbarrier_init(consumed + i, 1)
        cute.arch.mbarrier_init(scores, 1)
        cute.arch.mbarrier_init(read, consumers)
        cute.arch.mbarrier_init(prob, consumers)
        if c.const_expr(dim > 512):
            cute.arch.mbarrier_init(tail, 64)
            cute.arch.mbarrier_init(free, 1)
            cute.arch.mbarrier_init(rope_ready, 128)
        cute.arch.mbarrier_init_fence()
        cute.arch.mbarrier_arrive_and_expect_tx(q_full, panels * 8192)
        # Borrow the last KV slot until the MMA warp has copied Q to TMEM.
        for i in c.range_constexpr(panels):
            load_tile(
                q_atom, q_stage + i * 4096, q_full, tile_row, Int32(i * 64), batch
            )
    if warp == 8:
        cute.arch.alloc_tmem(512, tptr)
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tptr)
    base = tmem.toint()
    steps = Int32(1)
    for i in c.range_constexpr(8):
        steps = max(steps, stop[i] + 1)

    if warp < 4 or warp >= 9 + extra_warps:
        # Two lanes per producer each gather four KV rows. When the row
        # ends on a tile boundary, each lane can read its four IDs at once.
        producer = warp if warp < 4 else warp - 5 - extra_warps
        for t in c.range(steps, unroll=1):
            slot = t % 3
            keys = cute.make_rmem_tensor(4, Int32)
            first = 64 * t + producer * 8 + (tid % 2) * 4
            if c.const_expr(full_tiles):
                ptr = ids + row * width + first
                src = cute.make_ptr(Int32, ptr.toint(), ids.memspace, assumed_align=16)
                cute.autovec_copy(view(src, Int32(0), 4), keys)
            else:
                for j in c.range_constexpr(4):
                    keys[j] = view(ids, row * width + min(first + j, width - 1), 1)[0]
            if t == 2:
                cute.arch.mbarrier_wait(q_release, 0)
            cute.arch.mbarrier_wait(consumed + slot, ((t // 3) % 2) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + slot, 8192)
            if tid % 32 < 2:
                i = tid % 2
                gather(
                    atom,
                    sk + slot * 32768 + producer * 512 + i * 256,
                    full + slot,
                    keys,
                    0,
                    8,
                    4096,
                )

    if c.const_expr(dim > 512):
        if warp >= 9 and warp < 11:
            token = (tid - 288) // 8
            lane = tid % 8
            for t in c.range(steps, unroll=1):
                index = cute.make_rmem_tensor(8, Int32)
                for i in c.range_constexpr(8):
                    n = t * 64 + token + 8 * i
                    index[i] = max(0, view(ids, row * width + min(n, width - 1), 1)[0])
                cute.arch.mbarrier_wait(free, (t % 2) ^ 1)
                for i in c.range_constexpr(8):
                    j = token + 8 * i + (lane // 4) * 64
                    off = j * 32 + ((lane % 4) ^ ((j // 2) % 4)) * 8
                    copy_16b(rope + off, kv + index[i] * 576 + 512 + lane * 8)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_mbarrier_arrive_noinc(tail)

    if warp == 8:
        cute.arch.mbarrier_wait(q_full, 0)
        tcgen05_fence_after_thread_sync()
        with cute.arch.elect_one():
            _stage_q(base + 256, q_stage.toint() >> 4, panels)
            cute.nvgpu.tcgen05.commit(q_release)
        if c.const_expr(dim > 512):
            cute.arch.mbarrier_wait(rope_ready, 0)
        # Schedule QK(t+1) while the softmax group consumes QK(t).
        for t in c.range(steps + 1, unroll=1):
            slot = t % 3
            if t < steps:
                cute.arch.mbarrier_wait(read, (t % 2) ^ 1)
                if c.const_expr(dim > 512):
                    cute.arch.mbarrier_wait(tail, t % 2)
                    tcgen05_fence_after_thread_sync()
                    with cute.arch.elect_one():
                        _mma(
                            base + 416,
                            base + 256,
                            rope.toint() >> 4,
                            Int32(0),
                            False,
                            True,
                        )
                        cute.nvgpu.tcgen05.commit(free)
                cute.arch.mbarrier_wait(full + slot, (t // 3) % 2)
                tcgen05_fence_after_thread_sync()
                with cute.arch.elect_one():
                    _mma(
                        base + 416,
                        base + 256,
                        (sk.toint() >> 4) + slot * 4096,
                        Int32(1 if c.const_expr(dim > 512) else 0),
                        False,
                        False,
                        panels,
                    )
                    cute.nvgpu.tcgen05.commit(scores)
            if t > 0:
                prev = (t - 1) % 3
                cute.arch.mbarrier_wait(prob, (t - 1) % 2)
                tcgen05_fence_after_thread_sync()
                with cute.arch.elect_one():
                    for i in c.range_constexpr(panels // 4):
                        _mma(
                            base + i * 128,
                            sp.toint() >> 4,
                            (sk.toint() >> 4) + prev * 4096 + value_offset + i * 2048,
                            t - 1,
                            True,
                            False,
                        )
                    cute.nvgpu.tcgen05.commit(consumed + prev)

    # For QK the two sets of 64 physical lanes hold complementary
    # stripes of Q. The tail follows the 512 channels staged by TMA.
    if c.const_expr(dim > 512):
        if warp >= 4 and warp < 8:
            head = tid % 64
            half = (tid - 128) // 64
            h = group * 64 + head
            last = cute.make_rmem_tensor(64, c.BFloat16)
            last.fill(0)
            src = q + Int64(q0 + head) * dim + 512 + half * 32
            if c.const_expr(heads % 64 == 0) or h < heads:
                cute.autovec_copy(
                    view(src, Int32(0), 32), view(last.iterator, Int32(0), 32)
                )
            tstore(base + 384, cute.recast_tensor(last, Int32))
            cute.arch.fence_view_async_tmem_op("store")
            before_sync()
            cute.arch.mbarrier_arrive(rope_ready)
    # Warps 4/6 and 5/7 each exchange scores with their counterpart.
    if warp >= 4 and warp < 8 and (warp % 2 == 0 or consumers == 128):
        r = tid - 128
        head = r % 64
        half = r // 64
        h = group * 64 + head
        peak = Float32(-1e30)
        total = Float32(0)
        for t in c.range(steps, unroll=1):
            n = t * 64 + half * 32 + tid % 32
            idx = view(ids, row * width + min(n, width - 1), 1)[0]
            mask = cute.arch.vote_ballot_sync((n < width) & (idx >= 0))
            cute.arch.mbarrier_wait(scores, t % 2)
            tcgen05_fence_after_thread_sync()
            x = tload(base + 416 + half * 32, 32)
            y = tload(base + 416 + (half ^ 1) * 32, 32)
            cute.arch.fence_view_async_tmem_op("load")
            before_sync()
            cute.arch.mbarrier_arrive(read)
            # Assign half the keys to each lane, trading the other half
            # with its peer before the two partial dot products are added.
            exchange = cute.make_rmem_tensor(32, Float32)
            for i in c.range_constexpr(32):
                exchange[i] = y[i]
            for i in c.range_constexpr(8):
                cute.autovec_copy(
                    view(exchange.iterator, Int32(i * 4), 4),
                    view(scratch, (r ^ 64) * 4 + i * 512, 4),
                )
            cute.arch.barrier(barrier_id=1, number_of_threads=consumers, aligned=False)
            for i in c.range_constexpr(8):
                cute.autovec_copy(
                    view(scratch, r * 4 + i * 512, 4),
                    view(exchange.iterator, Int32(i * 4), 4),
                )
            s = cute.make_rmem_tensor(32, Float32)
            for i in c.range_constexpr(32):
                s[i] = x[i] + exchange[i] if (mask >> i) & 1 else -Float32.inf
            local = s.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
            peer[r] = local
            cute.arch.barrier(barrier_id=1, number_of_threads=consumers, aligned=False)
            candidate = cute.arch.fmax(local, peer[r ^ 64]) * logscale
            cute.arch.barrier(barrier_id=1, number_of_threads=consumers, aligned=False)
            rescale = cute.arch.vote_any_sync(candidate - peak > 6)
            new_peak = cute.arch.fmax(peak, candidate) if rescale else peak
            alpha = cute.math.exp2(peak - new_peak, fastmath=True)
            p = cute.make_rmem_tensor(32, c.BFloat16)
            pair_sum = (Float32(0), Float32(0))
            for i in c.range_constexpr(16):
                exponent = cute.arch.fma_packed_f32x2(
                    (s[2 * i], s[2 * i + 1]),
                    (Float32(logscale), Float32(logscale)),
                    (-new_peak, -new_peak),
                )
                even = cute.math.exp2(exponent[0], fastmath=True)
                odd = cute.math.exp2(exponent[1], fastmath=True)
                pair_sum = cute.arch.add_packed_f32x2(pair_sum, (even, odd))
                p[2 * i] = c.BFloat16(even)
                p[2 * i + 1] = c.BFloat16(odd)
            total = total * alpha + (pair_sum[0] + pair_sum[1])
            if t > 0:
                cute.arch.mbarrier_wait(consumed + (t - 1) % 3, ((t - 1) // 3) % 2)
                tcgen05_fence_after_thread_sync()
                # Paired warps see the same maximum and update complementary O stripes.
                if rescale:
                    _rescale(base, alpha, panels)
            _publish_p(sp, p, head, half)
            cute.arch.fence_view_async_shared()
            before_sync()
            cute.arch.mbarrier_arrive(prob)
            peak = new_peak

        peer[r] = total
        cute.arch.barrier(barrier_id=1, number_of_threads=consumers, aligned=False)
        z = total + peer[r ^ 64]
        sink_logit = view(sinks, min(h, heads - 1), 1)[0]
        sink = sink_logit * 1.4426950408889634
        # The sink contributes only to the denominator. If all entries
        # are masked and the sink is disabled, return zero and log(0).
        norm = cute.arch.fmax(peak, sink)
        w = cute.math.exp2(peak - norm, fastmath=True)
        denom = w * z + cute.math.exp2(sink - norm, fastmath=True)
        inv = w / denom if denom > 0 else Float32(0)
        if half == 0 and h < heads:
            logsum = (norm + cute.math.log2(denom, fastmath=True)) * 0.6931471805599453
            # With zero key mass the sink alone sets LSE, even below the
            # finite sentinel used for the initial peak.
            view(lse, q0 + head, 1)[0] = sink_logit if w * z == 0 else logsum
        cute.arch.mbarrier_wait(consumed + ((steps - 1) % 3), ((steps - 1) // 3) % 2)
        tcgen05_fence_after_thread_sync()
        for i in c.range_constexpr(panels):
            xout = tload(base + i * 32, 32)
            cute.arch.fence_view_async_tmem_op("load")
            frag = cute.make_rmem_tensor(32, c.BFloat16)
            for j in c.range_constexpr(32):
                frag[j] = c.BFloat16(xout[j] * inv)
            # All PV reads are complete. Reuse slot zero for SW128
            # panels, each shared by both halves of the softmax group.
            panel = (i // 4) * 4 + half * 2 + (i % 4) // 2
            for j in c.range_constexpr(4):
                pos = panel * 4096 + head * 64 + (((i % 2) * 4 + j) ^ (head & 7)) * 8
                cute.autovec_copy(
                    view(frag.iterator, Int32(j * 8), 8), view(sk, pos, 8)
                )
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=1, number_of_threads=consumers, aligned=False)
        if warp == 4:
            with cute.arch.elect_one():
                for p in c.range_constexpr(panels):
                    store_tile(writer, sk + p * 4096, tile_row, Int32(p * 64), batch)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        before_sync()
    cute.arch.sync_threads()
    if warp == 8:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _run(
    buf: tuple,
    t: Int32,
    width: Int32,
    rows: Int32,
    heads: c.Constexpr,
    dim: c.Constexpr,
    full_tiles: c.Constexpr,
    num: c.Constexpr,
    den: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    stride = 512 if c.const_expr(dim == 256) else dim
    values = 256 if c.const_expr(dim == 256) else 512
    global_k = cute.make_tensor(
        buf[1], cute.make_layout((512, rows), stride=(1, stride))
    )
    panel = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 1))
    )
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), global_k, panel, (64, 1)
    )
    if c.const_expr(heads % 64):
        layout = cute.make_layout(
            (values, heads, t), stride=(1, values, heads * values)
        )
        qlayout = cute.make_layout((dim, heads, t), stride=(1, dim, heads * dim))
        tile = (64, 64, 1)
    else:
        layout = cute.make_layout((values, t * heads), stride=(1, values))
        qlayout = cute.make_layout((dim, t * heads), stride=(1, dim))
        tile = (64, 64)
    transfer = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout(tile)
    )
    writer, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(),
        cute.make_tensor(buf[4], layout),
        transfer,
        tile,
    )
    q_atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(buf[0], qlayout),
        transfer,
        tile,
    )
    warps = 15 if c.const_expr(dim > 512) else 13
    _kernel.set_name_prefix(f"loom_sparse_fwd_h{heads}_d{dim}", keep_mangled_name=False)
    _kernel(buf, atom, q_atom, writer, width, heads, dim, full_tiles, num / den).launch(
        grid=(t * ((heads + 63) // 64), 1, 1), block=(32 * warps, 1, 1), stream=stream
    )


def forward_lse(
    q: Tensor, kv: Tensor, ids: Tensor, sinks: Tensor, scale: float
) -> tuple[Tensor, Tensor]:
    """Return BF16 attention [T,H,V] and FP32 log-normalizers [T,H].

    With 256-wide queries each row holds a 256-wide K then a 256-wide V.
    Otherwise the whole latent supplies K and its first 512 channels supply V.
    IDs must be -1 or valid KV rows. Repeated rows contribute
    once per occurrence. An empty row with a disabled sink returns (0, -inf).
    """
    t, h, d = q.shape
    stride, v = kv_widths(d)
    if kv.ndim != 2 or kv.size(1) != stride:
        raise ValueError("Expected matching KV rows")
    if not q.dtype == kv.dtype == torch.bfloat16:
        raise ValueError("Expected BF16 Q/KV")
    if ids.dtype != torch.int32 or sinks.dtype != torch.float32:
        raise ValueError("Expected int32 IDs and FP32 sinks")
    if max(t * h, kv.numel(), ids.numel()) >= 1 << 31:
        raise ValueError("Q rows, KV and IDs must fit in signed int32 offsets")
    # The shared launch helper validates contiguity, alignment, and device.
    out = q.new_empty((t, h, v))
    lse = q.new_empty((t, h), dtype=torch.float32)
    if not t:
        return out, lse
    # For trainer-sampler consistency, match FlashMLA's cast of log2(e) to fp32,
    # even though the actual arithmetic is done in fp64. This avoids 1 ULP
    # errors from using the exact fp64 value of log2(e) when computing scales.
    log2e_f32 = 1.4426950216293335
    ratio = (scale * log2e_f32).as_integer_ratio()
    launch(
        _run,
        (q, kv, ids, sinks, out, lse),
        (t, ids.size(1), kv.size(0)),
        h,
        d,
        int(ids.size(1) % 64 == 0),
        *ratio,
    )
    return out, lse
