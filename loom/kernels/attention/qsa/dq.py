"""Native Blackwell indexed dQ. One CTA covers 16 queries and 8 GQA heads."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from torch import Tensor

from .sm100 import copy_16b, launch, mma, swizzle, tload, tstore, view


@cute.jit
def _load_rows(src: cute.Pointer, dst: cute.Pointer, row: Int32, lane: Int32) -> None:
    for i in c.range_constexpr(4):
        d = i * 64 + lane * 8
        copy_16b(dst + swizzle(row, d), src + d)


@cute.kernel
def _indexed_dq(buf: tuple, words: Int32, heads: c.Constexpr) -> None:
    q, k, v, do, dq, lse, delta, pages, lengths, mask, ranges = buf
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    block, _, _ = cute.arch.block_idx()
    batch, head = block // heads, block % heads
    span = view(ranges, batch * 4, 4)
    start, end, key, first = span[0], span[1], span[2], span[3]
    last = first + (end - start) - 1
    length = view(lengths, batch, 1)[0]
    tiles = (length + 63) // 64
    alloc = SmemAllocator()
    # 224 KiB shared, in BF16 elements: Q, dO, two K tiles and one V tile.
    s = alloc.allocate_array(c.BFloat16, 112 * 1024, byte_alignment=1024)
    sq, so, sk, sv = s, s + 32768, s + 65536, s + 98304
    bars = alloc.allocate_array(Int64, 11)
    tbuf = alloc.allocate_array(Int32)
    # Two stages of K, one of V. Signal V reuse together with S and dP.
    kfull = bars
    kfree = bars + 2
    vfull = bars + 4
    ready = bars + 6
    done = bars + 8
    result = bars + 10
    if tid == 0:
        for i in c.range_constexpr(2):
            cute.arch.mbarrier_init(kfull + i, 128)
            cute.arch.mbarrier_init(kfree + i, 1)
            cute.arch.mbarrier_init(ready + i, 1)
            cute.arch.mbarrier_init(done + i, 128)
        cute.arch.mbarrier_init(vfull, 128)
        cute.arch.mbarrier_init(result, 1)
        cute.arch.mbarrier_init_fence()
    if warp == 8:
        cute.arch.alloc_tmem(512, tbuf)
        cute.arch.relinquish_tmem_alloc_permit()
    # Eight threads per head.
    if tid < 256:
        for x in c.range_constexpr(4):
            r = x * 32 + tid // 8
            off = ((min(end - 1, start + r // 8) * heads + head) * 8 + r % 8) * 256
            _load_rows(q + off, sq, r, tid % 8)
            _load_rows(do + off, so, r, tid % 8)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tbuf)
    base = tmem.toint()
    # The loader keeps K for a second use by dS K. V is released after dO V.T.
    if warp < 4:
        cute.arch.setmaxregister_decrease(96)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            row = tid // 8
            group = view(pages, batch * words * 32 + t * 16 + row // 4, 16)
            groups = (group[0], group[4], group[8], group[12])
            cute.arch.mbarrier_wait(kfree + slot, phase ^ 1)
            for i in c.range_constexpr(4):
                off = ((key + min(last, groups[i] * 4 + row % 4)) * heads + head) * 256
                _load_rows(k + off, sk + slot * 16384, row + i * 16, tid % 8)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(kfull + slot)
            if t > 0:
                cute.arch.mbarrier_wait(ready + (slot ^ 1), ((t - 1) // 2) % 2)
            for i in c.range_constexpr(4):
                off = ((key + min(last, groups[i] * 4 + row % 4)) * heads + head) * 256
                _load_rows(v + off, sv, row + i * 16, tid % 8)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(vfull)
    # Overlap the next QK and dO V with the previous tile’s softmax.
    if warp == 8:
        aq, ao = sq.toint() >> 4, so.toint() >> 4
        ak, av = sk.toint() >> 4, sv.toint() >> 4
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            score = base + slot * 128
            cute.arch.mbarrier_wait(kfull + slot, phase)
            with cute.arch.elect_one():
                mma(score, aq, ak + slot * 2048, Int32(0), "score")
            cute.arch.mbarrier_wait(vfull, slot)
            with cute.arch.elect_one():
                mma(score + 64, ao, av, Int32(0), "score")
                cute.nvgpu.tcgen05.commit(ready + slot)
            if t > 0:
                prev = slot ^ 1
                cute.arch.mbarrier_wait(done + prev, ((t - 1) // 2) % 2)
                tcgen05_fence_after_thread_sync()
                with cute.arch.elect_one():
                    mma(
                        base + 256,
                        base + prev * 128,
                        ak + prev * 2048,
                        t - 1,
                        "dq",
                    )
                    cute.nvgpu.tcgen05.commit(kfree + prev)
        last = (tiles - 1) % 2
        cute.arch.mbarrier_wait(done + last, ((tiles - 1) // 2) % 2)
        tcgen05_fence_after_thread_sync()
        with cute.arch.elect_one():
            mma(
                base + 256,
                base + last * 128,
                ak + last * 2048,
                tiles - 1,
                "dq",
            )
            cute.nvgpu.tcgen05.commit(result)
    # Each warp owns 32 rows of TMEM. Reuse S for the BF16 dS operand.
    if warp >= 4 and warp < 8:
        cute.arch.setmaxregister_increase(232)
        r = tid - 128
        qrow = start + r // 8
        qh = (min(qrow, end - 1) * heads + head) * 8 + r % 8
        ls = view(lse, qh, 1)[0]
        d = view(delta, qh, 1)[0]
        stop = length - 15 + r // 8
        tm = base + (warp % 4) * (32 << 16)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            bits = view(mask, (batch * 16 + r // 8) * words + t // 2, 1)[0] >> (
                slot * 16
            )
            cute.arch.mbarrier_wait(ready + slot, phase)
            tcgen05_fence_after_thread_sync()
            scores = tload(tm + slot * 128, 64)
            dp = tload(tm + slot * 128 + 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            ds = cute.make_rmem_tensor(64, c.BFloat16)
            for i in c.range_constexpr(64):
                live = (((bits >> (i // 4)) & 1) != 0) & (t * 64 + i < stop)
                prob = (
                    cute.math.exp2(scores[i] * 0.09016844005556021 - ls, fastmath=True)
                    if live
                    else Float32(0)
                )
                ds[i] = c.BFloat16((dp[i] - d) * prob * 0.0625)
            tstore(tm + slot * 128, cute.recast_tensor(ds, Int32))
            cute.arch.fence_view_async_tmem_op("store")
            cute.arch.mbarrier_arrive(done + slot)
        cute.arch.mbarrier_wait(result, 0)
        tcgen05_fence_after_thread_sync()
        for i in c.range_constexpr(4):
            out = tload(tm + 256 + i * 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            frag = cute.make_rmem_tensor(64, c.BFloat16)
            for j in c.range_constexpr(64):
                frag[j] = c.BFloat16(out[j])
            if qrow < end:
                cute.autovec_copy(frag, view(dq, qh * 256 + i * 64, 64))
    cute.arch.sync_threads()
    if warp == 8:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _run(
    buf: tuple, batches: Int32, words: Int32, heads: c.Constexpr, stream: cuda.CUstream
) -> None:
    _indexed_dq.set_name_prefix(f"loom_qsa_dq_h{heads}", keep_mangled_name=False)
    _indexed_dq(buf, words, heads).launch(
        grid=(batches * heads, 1, 1), block=(288, 1, 1), stream=stream
    )


def dq(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    do: Tensor,
    lse: Tensor,
    delta: Tensor,
    ranges: Tensor,
    pages: Tensor,
    lengths: Tensor,
    mask: Tensor,
) -> Tensor:
    result = torch.empty_like(q)
    launch(
        _run,
        (q, k, v, do, result, lse, delta, pages, lengths, mask, ranges),
        (len(ranges), mask.size(1)),
        k.size(1),
    )
    return result
