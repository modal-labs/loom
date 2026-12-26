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

from .sm100 import launch, load_row, mma, store_page, tload, tstore, view


@cute.kernel
def _indexed_dq(buf: tuple, words: Int32, capacity: Int32, heads: c.Constexpr) -> None:
    q, k, v, do, dq, lse, delta, pages, lengths, mask, ranges, cache = buf
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    block, head, _ = cute.arch.block_idx()
    # Adjacent CTAs reuse the same KV head. Schedule longer causal
    # prefixes first to leave less work for the final wave.
    batch = Int64(cute.arch.grid_dim()[0] - 1 - block)
    span = view(ranges, batch * 4, 4)
    start, end, key, first = span[0], span[1], span[2], span[3]
    last = first + (end - start) - 1
    length = view(lengths, batch, 1)[0]
    tiles = (length + 63) // 64
    alloc = SmemAllocator()
    # 224 KiB shared, in BF16 elements: Q, dO, two K tiles and one V tile.
    s = alloc.allocate_array(c.BFloat16, 112 * 1024, byte_alignment=1024)
    sq, so, sk, sv = s, s + 32768, s + 65536, s + 98304
    bars = alloc.allocate_array(Int64, 12)
    tbuf = alloc.allocate_array(Int32)
    # Two stages of K, one of V. Release V as soon as dP is ready.
    kfull = bars
    kfree = bars + 2
    score_ready = bars + 4
    dp_ready = bars + 6
    done = bars + 8
    vfull = bars + 10
    result = bars + 11
    if tid == 0:
        for i in c.range_constexpr(2):
            cute.arch.mbarrier_init(kfull + i, 128)
            cute.arch.mbarrier_init(kfree + i, 1)
            cute.arch.mbarrier_init(score_ready + i, 1)
            cute.arch.mbarrier_init(dp_ready + i, 1)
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
            qh = (min(end - 1, start + r // 8) * heads + head) * 8 + r % 8
            off = Int64(qh) * 256
            load_row(q + off, sq, r, tid % 8)
            load_row(do + off, so, r, tid % 8)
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
                pos = key + min(last, groups[i] * 4 + row % 4)
                off = Int64(pos * heads + head) * 256
                load_row(k + off, sk + slot * 16384, row + i * 16, tid % 8)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(kfull + slot)
            if t > 0:
                cute.arch.mbarrier_wait(dp_ready + (slot ^ 1), ((t - 1) // 2) % 2)
            for i in c.range_constexpr(4):
                pos = key + min(last, groups[i] * 4 + row % 4)
                off = Int64(pos * heads + head) * 256
                load_row(v + off, sv, row + i * 16, tid % 8)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(vfull)
    # Overlap QK with the previous tile's softmax, then release its K
    # after dS K so the next K load can overlap dO V.T.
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
                cute.nvgpu.tcgen05.commit(score_ready + slot)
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
            cute.arch.mbarrier_wait(vfull, slot)
            with cute.arch.elect_one():
                mma(score + 64, ao, av, Int32(0), "score")
                cute.nvgpu.tcgen05.commit(dp_ready + slot)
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
        rank = Int32(0)
        stop = length - 15 + r // 8
        tm = base + (warp % 4) * (32 << 16)
        for t in c.range(tiles, unroll=1):
            slot = t % 2
            phase = (t // 2) % 2
            bits = view(mask, (batch * 16 + r // 8) * words + t // 2, 1)[0] >> (
                slot * 16
            )
            # Compute probabilities while the MMA warp finishes the previous
            # dQ update and produces dP for this tile.
            cute.arch.mbarrier_wait(score_ready + slot, phase)
            tcgen05_fence_after_thread_sync()
            scores = tload(tm + slot * 128, 64)
            cute.arch.fence_view_async_tmem_op("load")
            prob = cute.make_rmem_tensor(64, Float32)
            remaining = stop - t * 64
            for i in c.range_constexpr(64):
                live = (((bits >> (i // 4)) & 1) != 0) & (i < remaining)
                prob[i] = (
                    cute.math.exp2(scores[i] * 0.09016844005556021 - ls, fastmath=True)
                    if live
                    else Float32(0)
                )
            cute.arch.mbarrier_wait(dp_ready + slot, phase)
            tcgen05_fence_after_thread_sync()
            dp = tload(tm + slot * 128 + 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            ds = cute.make_rmem_tensor(64, c.BFloat16)
            scale = (Float32(0.0625), Float32(0.0625))
            for i in c.range_constexpr(0, 64, 2):
                diff = cute.arch.sub_packed_f32x2((dp[i], dp[i + 1]), (d, d))
                prod = cute.arch.mul_packed_f32x2(diff, (prob[i], prob[i + 1]))
                grad = cute.arch.mul_packed_f32x2(prod, scale)
                ds[i] = c.BFloat16(grad[0])
                ds[i + 1] = c.BFloat16(grad[1])
            tstore(tm + slot * 128, cute.recast_tensor(ds, Int32))
            cute.arch.fence_view_async_tmem_op("store")
            cute.arch.mbarrier_arrive(done + slot)
            # In ascending order, the population count before each page
            # is its slot in the same query's dK/dV input. Eight heads
            # together write 128 bytes, including zeros on the diagonal.
            for j in c.range_constexpr(16):
                pos = rank + Int32(cute.arch.popc(bits & ((1 << j) - 1)))
                selected = (
                    (((bits >> j) & 1) != 0) & (j * 4 < remaining) & (pos < capacity)
                )
                values = cute.make_rmem_tensor(8, c.BFloat16)
                for i in c.range_constexpr(4):
                    values[i] = ds[4 * j + i]
                    values[i + 4] = c.BFloat16(prob[4 * j + i])
                index = ((Int64(qh // 8) * capacity + pos) * 8 + qh % 8) * 8
                store_page(
                    cache + index,
                    cute.recast_tensor(values, Int32),
                    Int32(selected),
                )
            rank += Int32(cute.arch.popc(bits & 0xFFFF))
        cute.arch.mbarrier_wait(result, 0)
        tcgen05_fence_after_thread_sync()
        for i in c.range_constexpr(4):
            out = tload(tm + 256 + i * 64, 64)
            cute.arch.fence_view_async_tmem_op("load")
            frag = cute.make_rmem_tensor(64, c.BFloat16)
            for j in c.range_constexpr(64):
                frag[j] = c.BFloat16(out[j])
            if qrow < end:
                cute.autovec_copy(frag, view(dq, Int64(qh) * 256 + i * 64, 64))
    cute.arch.sync_threads()
    if warp == 8:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _run(
    buf: tuple,
    batches: Int32,
    words: Int32,
    capacity: Int32,
    heads: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _indexed_dq.set_name_prefix(f"loom_qsa_dq_h{heads}", keep_mangled_name=False)
    _indexed_dq(buf, words, capacity, heads).launch(
        grid=(batches, heads, 1), block=(288, 1, 1), stream=stream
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
    capacity: int,
) -> tuple[Tensor, Tensor]:
    """Compute dQ and save BF16 dS and P for each selected four-token page."""
    result = torch.empty_like(q)
    cache = q.new_empty((len(q), k.size(1), capacity, 8, 8))
    launch(
        _run,
        (q, k, v, do, result, lse, delta, pages, lengths, mask, ranges, cache),
        (len(ranges), mask.size(1), capacity),
        k.size(1),
    )
    return result, cache
