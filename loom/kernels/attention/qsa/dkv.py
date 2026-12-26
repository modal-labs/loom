"""Sparse dK and dV on Blackwell, with deterministic accumulation by key tile."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from torch import Tensor

from .inverse import inverse
from .sm100 import copy_16b, launch, mma, swizzle, tload, view


@cute.jit
def _accum(base: Int32, sm: Int32, slot: Int32, add: Int32, value: c.Constexpr) -> None:
    # dK = dS.T Q and dV = P.T dO share the same layouts. Accumulate
    # their transposes in two 128-column halves of tensor memory.
    out = base + (384 if value else 256)
    left = sm + slot * 4096 + (2048 if value else 0)
    right = sm + 12288 + slot * 1024 + (512 if value else 0)
    for j in c.range_constexpr(2):
        mma(out + j * 64, left + j * 128, right, add, "dkv")


@cute.kernel
def _indexed_dkv(
    buf: tuple, nq: Int32, nk: Int32, heads: c.Constexpr, chunk: c.Constexpr
) -> None:
    q, k, v, do, lse, delta, idx, counts, grads, ranges = buf
    tile, part, h = cute.arch.block_idx()
    span = view(ranges, tile * 5, 5)
    query, qlen, key_start, klen, local = span[0], span[1], span[2], span[3], span[4]
    prefix = klen - qlen
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32
    count = view(counts, tile * cute.ceil_div(nq, chunk) + part, 1)[0]
    steps = cute.ceil_div(count, 8)
    # A CTA owns 64 keys for one KV head and one range of queries. The
    # inverse table omits rows that did not select a single key in this tile.
    ptr = Int64(tile) * nq + part * chunk
    smem = SmemAllocator()
    # 224 KiB per CTA. Two 64 KiB stages of Q and dO, 64 KiB of
    # stationary K and V, then two 16 KiB stages of dS and P.
    data = smem.allocate_array(BFloat16, 114688, byte_alignment=1024)
    addr = smem.allocate_array(Int32)
    bars = smem.allocate_array(Int64, 12)
    qfull = bars
    dofree = bars + 2
    ready = bars + 4
    done = bars + 6
    dofull = bars + 8
    qfree = bars + 10
    if tid == 0:
        for j in c.range_constexpr(2):
            cute.arch.mbarrier_init(qfull + j, 256)
            cute.arch.mbarrier_init(dofree + j, 1)
            cute.arch.mbarrier_init(ready + j, 1)
            cute.arch.mbarrier_init(done + j, 256)
            cute.arch.mbarrier_init(dofull + j, 256)
            cute.arch.mbarrier_init(qfree + j, 1)
        cute.arch.mbarrier_init_fence()
    if warp == 16:
        cute.arch.alloc_tmem(512, addr)
        cute.arch.relinquish_tmem_alloc_permit()
    sk = data + 65536
    sv = data + 81920
    if tid < 512 and count > 0:
        for st in c.range_constexpr(4):
            key = local + warp + st * 16
            a = ((key_start + min(key, klen - 1)) * heads + h) * 256 + lane * 8
            b = swizzle(warp + st * 16, lane * 8)
            copy_16b(sk + b, k + a)
            copy_16b(sv + b, v + a)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, addr)
    base = tmem.toint()
    # Eight producer warps each fetch one query's eight heads.
    if warp < 8:
        for it in c.range(steps, unroll=1):
            slot = it % 2
            phase = it // 2 % 2
            j = it * 8 + warp
            row = (
                query
                + part * chunk
                + (view(idx, ptr + min(j, count - 1), 1)[0] & 0xFFFF)
            )
            sq = data + slot * 32768
            so = sq + 16384
            cute.arch.mbarrier_wait(qfree + slot, phase ^ 1)
            for t in c.range_constexpr(8):
                a = ((row * heads + h) * 8 + t) * 256 + lane * 8
                b = swizzle(warp * 8 + t, lane * 8)
                copy_16b(sq + b, q + a)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(qfull + slot)
            cute.arch.mbarrier_wait(dofree + slot, phase ^ 1)
            for t in c.range_constexpr(8):
                a = ((row * heads + h) * 8 + t) * 256 + lane * 8
                b = swizzle(warp * 8 + t, lane * 8)
                copy_16b(so + b, do + a)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_mbarrier_arrive_noinc(dofull + slot)
    # Interleave score MMAs with the previous tile's two gradient MMAs.
    # The last gradient has no next score tile to hide behind.
    if warp == 16:
        sm = data.toint() >> 4
        for it in c.range(steps, unroll=1):
            slot = it % 2
            phase = it // 2 % 2
            cute.arch.mbarrier_wait(qfull + slot, phase)
            with cute.arch.elect_one():
                mma(
                    base + slot * 128,
                    sm + slot * 4096,
                    sm + 8192,
                    Int32(0),
                    "score",
                    64,
                )
            # Start the next Q load as soon as dK has consumed the old Q.
            if it > 0:
                prev = slot ^ 1
                cute.arch.mbarrier_wait(done + prev, ((it - 1) // 2) % 2)
                with cute.arch.elect_one():
                    _accum(base, sm, prev, it - 1, False)
                    cute.nvgpu.tcgen05.commit(qfree + prev)
            cute.arch.mbarrier_wait(dofull + slot, phase)
            with cute.arch.elect_one():
                mma(
                    base + slot * 128 + 64,
                    sm + slot * 4096 + 2048,
                    sm + 10240,
                    Int32(0),
                    "score",
                    64,
                )
                cute.nvgpu.tcgen05.commit(ready + slot)
            if it > 0:
                with cute.arch.elect_one():
                    _accum(base, sm, slot ^ 1, it - 1, True)
                    cute.nvgpu.tcgen05.commit(dofree + (slot ^ 1))
        if steps > 0:
            last = (steps - 1) % 2
            cute.arch.mbarrier_wait(done + last, ((steps - 1) // 2) % 2)
            with cute.arch.elect_one():
                _accum(base, sm, last, steps - 1, False)
                _accum(base, sm, last, steps - 1, True)
                cute.nvgpu.tcgen05.commit(dofree + last)
    # Each consumer warpgroup handles 32 keys. M=64 MMA occupies the
    # low 16 lanes of each warp. Apply the exact mask and causal tail.
    if warp >= 8 and warp < 16:
        w = (warp % 4) * 16 + lane % 16
        col = (warp // 4 % 2) * 32
        for it in c.range(steps, unroll=1):
            slot = it % 2
            phase = it // 2 % 2
            r = it * 8 + w // 8
            encoded = view(idx, ptr + min(r, count - 1), 1)[0]
            tok = part * chunk + (encoded & 0xFFFF)
            live = (encoded >> (16 + (col // 4))) & 255
            logs = view(lse, ((query + tok) * heads + h) * 8 + w % 8, 1)[0]
            corr = view(delta, ((query + tok) * heads + h) * 8 + w % 8, 1)[0]
            cute.arch.mbarrier_wait(ready + slot, phase)
            tcgen05_fence_after_thread_sync()
            score = tload(base + slot * 128 + col, 32)
            dp = tload(base + slot * 128 + col + 64, 32)
            cute.arch.fence_view_async_tmem_op("load")
            if lane < 16:
                p = cute.make_rmem_tensor(32, BFloat16)
                ds = cute.make_rmem_tensor(32, BFloat16)
                for cidx in c.range_constexpr(32):
                    visible = ((live >> (cidx // 4)) & 1) == 1
                    key = local + col + cidx
                    valid = visible & (key <= prefix + tok) & (r < count)
                    prob = (
                        cute.math.exp2(
                            score[cidx] * 0.09016844005556021 - logs, fastmath=True
                        )
                        if valid
                        else Float32(0.0)
                    )
                    p[cidx] = BFloat16(prob)
                    ds[cidx] = BFloat16((dp[cidx] - corr) * prob * 0.0625)
                sd = data + 98304 + slot * 8192
                for d in c.range_constexpr(4):
                    b = w * 64 + ((col + d * 8) ^ ((w % 8) * 8))
                    cute.autovec_copy(view(p.iterator, d * 8, 8), view(sd, b + 4096, 8))
                    cute.autovec_copy(view(ds.iterator, d * 8, 8), view(sd, b, 8))
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(done + slot)
    if steps > 0:
        cute.arch.mbarrier_wait(dofree + (steps - 1) % 2, ((steps - 1) // 2) % 2)
    if tid < 512:
        for half in c.range_constexpr(2):
            g = cute.make_rmem_tensor(32, Float32)
            g.fill(0.0)
            if count > 0:
                tcgen05_fence_after_thread_sync()
                vals = tload(base + 256 + tid // 128 * 64 + half * 32, 32)
                cute.arch.fence_view_async_tmem_op("load")
                for i in c.range_constexpr(32):
                    g[i] = vals[i]
            for i in c.range_constexpr(32):
                key = local + half * 32 + i
                dst = (
                    ((Int64(part) * 2 + tid // 256) * nk + key_start + key)
                    * heads
                    * 256
                    + h * 256
                    + tid % 256
                )
                if key < klen:
                    view(grads, dst, 1)[0] = grads.dtype(g[i])
    cute.arch.sync_threads()
    if warp == 16:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _launch(
    buf: tuple,
    nq: Int32,
    nk: Int32,
    tiles: Int32,
    heads: c.Constexpr,
    chunk: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _indexed_dkv.set_name_prefix(
        f"loom_qsa_dkv_h{heads}_c{chunk}", keep_mangled_name=False
    )
    _indexed_dkv(buf, nq, nk, heads, chunk).launch(
        grid=(tiles, cute.ceil_div(nq, chunk), heads),
        block=(544, 1, 1),
        stream=stream,
    )


def dkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    do: Tensor,
    lse: Tensor,
    delta: Tensor,
    flags: Tensor,
    ranges: Tensor,
    max_q: int,
) -> tuple[Tensor, Tensor]:
    """Compute packed dK,dV with one writer per document-local key tile."""
    # Keep up to eight partials through 128K. Larger Triton scans are
    # more expensive than reducing a few extra partials on longer inputs.
    chunk = 1 << min(14, max(12, (max_q - 1).bit_length() - 3))
    rows, counts = inverse(flags, ranges, max_q, chunk)
    # With one query chunk each CTA owns its final gradients. Round them on
    # store, reserving private FP32 partials for the ordered multi-chunk sum.
    chunks = counts.size(1)
    partials = k.new_empty(
        (chunks, 2, *k.shape), dtype=k.dtype if chunks == 1 else torch.float32
    )
    launch(
        _launch,
        (q, k, v, do, lse, delta, rows, counts, partials, ranges),
        (max_q, len(k), len(ranges)),
        k.size(1),
        chunk,
    )
    grads = partials[0] if chunks == 1 else partials.sum(0).bfloat16()
    return grads[0], grads[1]
