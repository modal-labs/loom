"""Native Blackwell indexed forward. One CTA covers 16 queries and 8 GQA heads."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from torch import Tensor

from .sm100 import launch, load_row, mma, tload, tstore, view


@cute.jit
def _needs_rescale(splits: cute.Pointer, slot: Int32) -> Int32:
    # One vote per softmax warp. The MMA and correction warps must agree.
    m = view(splits, slot * 4, 4)
    return m[0] | m[1] | m[2] | m[3]


@cute.jit
def _pv(
    base: Int32,
    av: Int32,
    t: Int32,
    slot: Int32,
    subphase: Int32,
    partial: cute.Pointer,
    rescaled: cute.Pointer,
    splits: cute.Pointer,
) -> Int32:
    # Usually all four 16-key MMAs can issue together. When a row changes
    # scale inside the tile, let the correction warps update the accumulator
    # between instructions. Only these tiles advance the extra barrier phase.
    tcgen05_fence_after_thread_sync()
    if _needs_rescale(splits, slot) != 0:
        for j in c.range_constexpr(4):
            if c.const_expr(j > 0):
                cute.arch.mbarrier_wait(rescaled, subphase)
                subphase = subphase ^ 1
                tcgen05_fence_after_thread_sync()
            with cute.arch.elect_one():
                mma(
                    base + 256,
                    base + slot * 64 + j * 8,
                    av + slot * 2048 + j * 512,
                    t + j,
                    "dq",
                    steps=1,
                )
                if c.const_expr(j < 3):
                    cute.nvgpu.tcgen05.commit(partial)
    else:
        with cute.arch.elect_one():
            mma(base + 256, base + slot * 64, av + slot * 2048, t, "dq")
    return subphase


@cute.jit
def _rescale(tm: Int32, factor: Float32) -> None:
    if cute.arch.vote_any_sync(factor != 1.0):
        for j in c.range_constexpr(4):
            x = tload(tm + 256 + j * 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            for half in c.range_constexpr(2):
                f = cute.make_rmem_tensor(32, Float32)
                for i in c.range_constexpr(32):
                    f[i] = x[i + half * 32] * factor
                tstore(
                    tm + 256 + j * 64 + half * 32,
                    cute.recast_tensor(f, Int32),
                )
        cute.arch.fence_view_async_tmem_op("store")


@cute.kernel
def _indexed_forward(buf: tuple, words: Int32, heads: c.Constexpr) -> None:
    q, k, v, out, lse, pages, lengths, mask, ranges = buf
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    block, _, _ = cute.arch.block_idx()
    batch = Int64(cute.arch.grid_dim()[0] // heads - 1 - block // heads)
    head = block % heads
    span = view(ranges, batch * 4, 4)
    start, end, key, first = span[0], span[1], span[2], span[3]
    limit = first + end - start - 1
    length = view(lengths, batch, 1)[0]
    tiles = (length + 63) // 64
    alloc = SmemAllocator()
    # 192 KiB for the resident Q tile and two stages each of K and V.
    s = alloc.allocate_array(c.BFloat16, 96 * 1024, byte_alignment=1024)
    sq, sk, sv = s, s + 32768, s + 65536
    # Two stages of four factors per row, followed by the final reciprocal.
    alpha = alloc.allocate_array(Float32, 2 * 4 * 128 + 128, byte_alignment=16)
    splits = alloc.allocate_array(Int32, 8, byte_alignment=16)
    bars = alloc.allocate_array(Int64, 16)
    partial, rescaled = bars + 14, bars + 15
    subphase = Int32(0)
    tbuf = alloc.allocate_array(Int32)
    # Each stage can reuse K after QK, but V must wait for PV.
    kfull, kfree = bars, bars + 2
    vfull, vfree = bars + 4, bars + 6
    ready, scaled, done = bars + 8, bars + 10, bars + 12
    if tid == 0:
        for i in c.range_constexpr(2):
            cute.arch.mbarrier_init(kfull + i, 128)
            cute.arch.mbarrier_init(kfree + i, 1)
            cute.arch.mbarrier_init(vfull + i, 128)
            cute.arch.mbarrier_init(vfree + i, 1)
            cute.arch.mbarrier_init(ready + i, 1)
            cute.arch.mbarrier_init(scaled + i, 128)
            cute.arch.mbarrier_init(done + i, 256)
        cute.arch.mbarrier_init(partial, 1)
        cute.arch.mbarrier_init(rescaled, 128)
        cute.arch.mbarrier_init_fence()
    if warp == 16:
        cute.arch.alloc_tmem(512, tbuf)
        cute.arch.relinquish_tmem_alloc_permit()
    if tid < 256:
        for x in c.range_constexpr(4):
            r = x * 32 + tid // 8
            qh = (min(end - 1, start + r // 8) * heads + head) * 8 + r % 8
            off = Int64(qh) * 256
            load_row(q + off, sq, r, tid % 8)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tbuf)
    base = tmem.toint()
    # Across the five warp groups, 56 + 56 + 192 + 136 + 40 registers
    # per lane use 61,440 of the 65,536 registers available to the CTA.
    if warp >= 16:
        cute.arch.setmaxregister_decrease(40)
    # K is released by QK earlier than V by PV. Use independent producer
    # warp groups so a full V pipeline cannot stall the next K gather.
    if warp < 8:
        src, dst = (k, sk) if warp < 4 else (v, sv)
        free, full = (kfree, kfull) if warp < 4 else (vfree, vfull)
        cute.arch.setmaxregister_decrease(56)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            row = (tid % 128) // 8
            group = view(pages, batch * words * 32 + t * 16 + row // 4, 16)
            groups = (group[0], group[4], group[8], group[12])
            cute.arch.mbarrier_wait(free + slot, phase ^ 1)
            for i in c.range_constexpr(4):
                pos = key + min(limit, groups[i] * 4 + row % 4)
                off = Int64(pos * heads + head) * 256
                load_row(src + off, dst + slot * 16384, row + i * 16, tid % 8)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(full + slot)
    # Overlap the next QK with softmax and rescaling for this tile.
    # Both warp groups signal done before the MMA warp accumulates PV.
    if warp == 16:
        aq = sq.toint() >> 4
        ak, av = sk.toint() >> 4, sv.toint() >> 4
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            cute.arch.mbarrier_wait(kfull + slot, phase)
            with cute.arch.elect_one():
                mma(base + slot * 64, aq, ak + slot * 2048, Int32(0), "score")
                cute.nvgpu.tcgen05.commit(ready + slot)
                cute.nvgpu.tcgen05.commit(kfree + slot)
            if t > 0:
                prev = slot ^ 1
                cute.arch.mbarrier_wait(done + prev, ((t - 1) // 2) % 2)
                cute.arch.mbarrier_wait(vfull + prev, ((t - 1) // 2) % 2)
                subphase = _pv(
                    base, av, t - 1, prev, subphase, partial, rescaled, splits
                )
                with cute.arch.elect_one():
                    cute.nvgpu.tcgen05.commit(vfree + prev)
        last = (tiles - 1) % 2
        cute.arch.mbarrier_wait(done + last, ((tiles - 1) // 2) % 2)
        cute.arch.mbarrier_wait(vfull + last, ((tiles - 1) // 2) % 2)
        subphase = _pv(base, av, tiles - 1, last, subphase, partial, rescaled, splits)
        with cute.arch.elect_one():
            cute.nvgpu.tcgen05.commit(vfree + last)
    r = tid % 128
    qrow = start + r // 8
    qh = (qrow * heads + head) * 8 + r % 8
    tm = base + (warp % 4) * (32 << 16)
    if warp >= 8 and warp < 12:
        cute.arch.setmaxregister_increase(192)
        stop = length - 15 + r // 8
        # One lane owns the online softmax of a single query head.
        peak = Float32(-1e30)
        denom = Float32(0)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            bits = view(mask, (batch * 16 + r // 8) * words + t // 2, 1)[0] >> (
                slot * 16
            )
            cute.arch.mbarrier_wait(ready + slot, phase)
            tcgen05_fence_after_thread_sync()
            dots = tload(tm + slot * 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            scores = cute.make_rmem_tensor(64, Float32)
            # A group has four keys. Fold the causal diagonal into a page
            # mask for each offset, so each score needs just one bit test.
            remaining = max(0, stop - t * 64)
            live = cute.make_rmem_tensor(4, Int32)
            for i in c.range_constexpr(4):
                count = min(16, (remaining + 3 - i) // 4)
                live[i] = bits & ((1 << count) - 1)
            scale = (Float32(0.09016844005556021),) * 2
            for i in c.range_constexpr(0, 64, 2):
                pair = cute.arch.mul_packed_f32x2((dots[i], dots[i + 1]), scale)
                for h in c.range_constexpr(2):
                    keep = (live[(i + h) % 4] >> (i // 4)) & 1
                    scores[i + h] = pair[h] if keep != 0 else -Float32.inf
            # Neighbors can insert or drop whole fragments. Keep every
            # reduction, including the running sum, on the same 16 keys
            # as the PV instruction so a masked fragment is a no-op.
            fragment = cute.make_rmem_tensor(16, Float32)
            p = cute.make_rmem_tensor(64, c.BFloat16)
            changed = Int32(0)
            for j in c.range_constexpr(4):
                for i in c.range_constexpr(16):
                    fragment[i] = scores[j * 16 + i]
                mx = fragment.load().reduce(cute.ReductionOp.MAX, peak, 0)
                # Delay small rescales until probabilities exceed 2**8.
                new = mx if mx > peak + 8.0 else peak
                factor = cute.math.exp2(peak - new, fastmath=True)
                view(alpha, slot * 512 + j * 128 + r, 1)[0] = factor
                if c.const_expr(j > 0):
                    # The first live fragment has no prior output to rescale.
                    changed = changed | Int32((new != peak) & (peak > Float32(-1e30)))
                for i in c.range_constexpr(0, 16, 2):
                    pair = cute.arch.sub_packed_f32x2(
                        (fragment[i], fragment[i + 1]), (new, new)
                    )
                    for h in c.range_constexpr(2):
                        fragment[i + h] = cute.math.exp2(pair[h], fastmath=True)
                        p[j * 16 + i + h] = c.BFloat16(fragment[i + h])
                denom = denom * factor + fragment.load().reduce(
                    cute.ReductionOp.ADD, Float32(0), 0
                )
                peak = new
            warp_changed = cute.arch.vote_any_sync(changed != 0)
            if r % 32 == 0:
                view(splits, slot * 4 + r // 32, 1)[0] = Int32(warp_changed)
            cute.arch.mbarrier_arrive(scaled + slot)
            tstore(tm + slot * 64, cute.recast_tensor(p, Int32))
            cute.arch.fence_view_async_tmem_op("store")
            if t == tiles - 1:
                view(alpha, 1024 + r, 1)[0] = (
                    1.0 / denom if denom > 0.0 else Float32(0.0)
                )
            cute.arch.mbarrier_arrive(done + slot)
        if qrow < end:
            view(lse, qh, 1)[0] = (
                peak + cute.math.log2(denom, fastmath=True)
                if denom > 0.0
                else Float32.inf
            )
    # Rescale the accumulated output in TMEM and normalize once at the end.
    if warp >= 12 and warp < 16:
        cute.arch.setmaxregister_increase(136)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            cute.arch.mbarrier_wait(scaled + slot, phase)
            split = _needs_rescale(splits, slot)
            if t > 0:
                factor = view(alpha, slot * 512 + r, 1)[0]
                cute.arch.mbarrier_wait(vfree + (slot ^ 1), ((t - 1) // 2) % 2)
                tcgen05_fence_after_thread_sync()
                _rescale(tm, factor)
            cute.arch.mbarrier_arrive(done + slot)
            if split != 0:
                for j in c.range_constexpr(3):
                    factor = view(alpha, slot * 512 + (j + 1) * 128 + r, 1)[0]
                    cute.arch.mbarrier_wait(partial, subphase)
                    subphase = subphase ^ 1
                    tcgen05_fence_after_thread_sync()
                    _rescale(tm, factor)
                    cute.arch.mbarrier_arrive(rescaled)
        last = (tiles - 1) % 2
        cute.arch.mbarrier_wait(vfree + last, ((tiles - 1) // 2) % 2)
        tcgen05_fence_after_thread_sync()
        inv = view(alpha, 1024 + r, 1)[0]
        for j in c.range_constexpr(4):
            z = tload(tm + 256 + j * 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            frag = cute.make_rmem_tensor(64, c.BFloat16)
            for i in c.range_constexpr(64):
                frag[i] = c.BFloat16(z[i] * inv)
            if qrow < end:
                cute.autovec_copy(frag, view(out, Int64(qh) * 256 + j * 64, 64))
    cute.arch.sync_threads()
    if warp == 16:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _run(
    buf: tuple, batches: Int32, words: Int32, heads: c.Constexpr, stream: cuda.CUstream
) -> None:
    _indexed_forward.set_name_prefix(
        f"loom_qsa_forward_h{heads}", keep_mangled_name=False
    )
    _indexed_forward(buf, words, heads).launch(
        grid=(batches * heads, 1, 1), block=(640, 1, 1), stream=stream
    )


def indexed_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    ranges: Tensor,
    pages: Tensor,
    lengths: Tensor,
    mask: Tensor,
) -> None:
    """Fill the selected query rows of out and the corresponding log2 LSE."""
    launch(
        _run,
        (
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            out,
            lse,
            pages,
            lengths,
            mask,
            ranges,
        ),
        (len(ranges), mask.size(1)),
        k.size(1),
    )
