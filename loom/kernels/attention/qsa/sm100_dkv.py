"""Sparse dK and dV on Blackwell, with deterministic accumulation by key tile."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from torch import Tensor

from ..sparse.sm100 import load_atom, load_tile
from .inverse import inverse
from .sm100 import launch, mma, tload, view


@cute.jit
def _accum(
    base: Int32,
    sm: Int32,
    slot: Int32,
    add: Int32,
    value: c.Constexpr,
) -> None:
    # dK = dS.T Q and dV = P.T dO share the same layouts. Accumulate
    # their transposes in two 128-column halves of tensor memory.
    out = base + (128 if value else 0)
    left = sm + slot * 4096 + (2048 if value else 0)
    right = sm + 8192 + slot * 1024 + (512 if value else 0)
    for j in c.range_constexpr(2):
        mma(out + j * 64, left + j * 128, right, add, "dkv")


@cute.jit
def _load_pages(
    cache: cute.Pointer,
    bases: cute.Pointer,
    idx: cute.Pointer,
    data: cute.Pointer,
    ready: cute.Pointer,
    free: cute.Pointer,
    ptr: Int64,
    count: Int32,
    start: Int32,
    capacity: Int32,
    head: Int32,
    heads: c.Constexpr,
) -> None:
    # Two groups of eight warps fill alternating stages. Each warp gathers
    # one query, with eight lanes per page and one lane per GQA head.
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32
    slot = warp // 8 - 1
    for it in c.range(slot, cute.ceil_div(count, 8), 2, unroll=1):
        j = it * 8 + warp % 8
        index = ptr + min(j, count - 1)
        encoded = view(idx, index, 1)[0]
        row = start + (encoded & 0xFFFF)
        rank = view(bases, index, 1)[0]
        bits = ((encoded >> 16) & 0xFFFF) if j < count else Int32(0)
        values = cute.make_rmem_tensor(32, BFloat16)
        values.fill(0.0)
        for t in c.range_constexpr(4):
            page = t * 4 + lane // 8
            pos = rank + Int32(cute.arch.popc(bits & ((1 << page) - 1)))
            if (((bits >> page) & 1) != 0) & (pos < capacity):
                off = (
                    ((Int64(row) * heads + head) * capacity + pos) * 8 + lane % 8
                ) * 8
                frag = cute.make_rmem_tensor(8, BFloat16)
                cute.autovec_copy(view(cache, off, 8), frag)
                for i in c.range_constexpr(8):
                    values[t * 8 + i] = frag[i]
        # Split the interleaved records into SW128 dS and P operands.
        cute.arch.mbarrier_wait(free + slot, (it // 2) % 2 ^ 1)
        dst = data + 65536 + slot * 8192
        r = (warp % 8) * 8 + lane % 8
        for t in c.range_constexpr(4):
            page = t * 4 + lane // 8
            offset = r * 64 + ((page * 4) ^ ((r % 8) * 8))
            for z in c.range_constexpr(2):
                frag4 = cute.make_rmem_tensor(4, BFloat16)
                for i in c.range_constexpr(4):
                    frag4[i] = values[t * 8 + 4 * z + i]
                cute.autovec_copy(frag4, view(dst, offset + 4096 * z, 4))
        cute.arch.fence_view_async_shared()
        cute.arch.mbarrier_arrive(ready + slot)


@cute.jit
def _load_heads(
    atom: cute.CopyAtom,
    dst: cute.Pointer,
    ready: cute.Pointer,
    row: Int32,
) -> None:
    # Four 8 x 64 panels cover one query's eight BF16 heads.
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(ready, 4096)
        for i in c.range_constexpr(4):
            load_tile(atom, dst + i * 512, ready, row, Int32(i * 64))


@cute.kernel
def _indexed_dkv(
    buf: tuple,
    atoms: tuple,
    max_q: Int32,
    nk: Int32,
    capacity: Int32,
    heads: c.Constexpr,
    chunk: c.Constexpr,
) -> None:
    cache, idx, counts, bases, grads, ranges = buf
    tile, part, h = cute.arch.block_idx()
    span = view(ranges, Int64(tile) * 5, 5)
    query, key_start, klen, local = span[0], span[2], span[3], span[4]
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    count = view(counts, Int64(tile) * cute.ceil_div(max_q, chunk) + part, 1)[0]
    steps = cute.ceil_div(count, 8)
    # A CTA owns 64 keys for one KV head and one range of queries. The
    # inverse table omits rows that did not select a single key in this tile.
    ptr = Int64(tile) * max_q + part * chunk
    smem = SmemAllocator()
    # Two stages of Q/dO (128 KiB total) and dS/P (32 KiB).
    issuer = 24
    data = smem.allocate_array(BFloat16, 81920, byte_alignment=1024)
    addr = smem.allocate_array(Int32)
    bars = smem.allocate_array(Int64, 10)
    qfull, qfree = bars, bars + 2
    dofull, dofree = bars + 4, bars + 6
    score_ready = bars + 8
    if tid == 0:
        for j in c.range_constexpr(2):
            cute.arch.mbarrier_init(qfull + j, 8)
            cute.arch.mbarrier_init(score_ready + j, 256)
            cute.arch.mbarrier_init(dofree + j, 1)
            cute.arch.mbarrier_init(dofull + j, 8)
            cute.arch.mbarrier_init(qfree + j, 1)
        cute.arch.mbarrier_init_fence()
    if warp == issuer:
        cute.arch.alloc_tmem(256, addr)
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, addr)
    base = tmem.toint()
    # Eight producer warps each fetch one query's eight heads.
    if warp < 8:
        for it in c.range(steps, unroll=2):
            slot = it % 2
            phase = it // 2 % 2
            j = it * 8 + warp
            row = (
                query
                + part * chunk
                + (view(idx, ptr + min(j, count - 1), 1)[0] & 0xFFFF)
            )
            start = (row * heads + h) * 8
            sq = data + slot * 32768 + warp * 2048
            so = sq + 16384
            cute.arch.mbarrier_wait(qfree + slot, phase ^ 1)
            _load_heads(atoms[0], sq, qfull + slot, start)
            cute.arch.mbarrier_wait(dofree + slot, phase ^ 1)
            _load_heads(atoms[1], so, dofull + slot, start)
    if warp == issuer:
        sm = data.toint() >> 4
        for it in c.range(steps, unroll=1):
            slot = it % 2
            phase = it // 2 % 2
            cute.arch.mbarrier_wait(qfull + slot, phase)
            cute.arch.mbarrier_wait(score_ready + slot, phase)
            with cute.arch.elect_one():
                _accum(base, sm, slot, it, False)
                cute.nvgpu.tcgen05.commit(qfree + slot)
            cute.arch.mbarrier_wait(dofull + slot, phase)
            with cute.arch.elect_one():
                _accum(base, sm, slot, it, True)
                cute.nvgpu.tcgen05.commit(dofree + slot)
    if warp >= 8 and warp < issuer:
        _load_pages(
            cache,
            bases,
            idx,
            data,
            score_ready,
            dofree,
            ptr,
            count,
            query + part * chunk,
            capacity,
            h,
            heads,
        )
    # The two page loaders can finish a stage apart. Wait for the
    # issuer before testing the final barrier's parity.
    cute.arch.sync_threads()
    if steps > 0:
        cute.arch.mbarrier_wait(dofree + (steps - 1) % 2, ((steps - 1) // 2) % 2)
    if tid < 512:
        dst = (
            ((Int64(part) * 2 + tid // 256) * nk + key_start + local) * heads * 256
            + h * 256
            + tid % 256
        )
        # The additional page loaders leave fewer registers per thread.
        width = 32
        grad = base + tid // 128 * 64
        for start in c.range_constexpr(0, 64, width):
            g = cute.make_rmem_tensor(width, Float32)
            g.fill(0.0)
            if count > 0:
                tcgen05_fence_after_thread_sync()
                vals = tload(grad + start, width)
                cute.arch.fence_view_async_tmem_op("load")
                for i in c.range_constexpr(width):
                    g[i] = vals[i]
            for i in c.range_constexpr(width):
                if local + start + i < klen:
                    view(grads, dst + (start + i) * heads * 256, 1)[0] = grads.dtype(
                        g[i]
                    )
    cute.arch.sync_threads()
    if warp == issuer:
        cute.arch.dealloc_tmem(tmem, 256)


@cute.jit
def _launch(
    buf: tuple,
    max_q: Int32,
    nk: Int32,
    total_q: Int32,
    tiles: Int32,
    capacity: Int32,
    heads: c.Constexpr,
    chunk: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _indexed_dkv.set_name_prefix(
        f"loom_qsa_dkv_h{heads}_c{chunk}", keep_mangled_name=False
    )
    # Q and dO span the full pack. Each inverse list spans at most max_q rows.
    atoms = (
        load_atom(buf[0], total_q * heads * 8, 8, 256),
        load_atom(buf[1], total_q * heads * 8, 8, 256),
    )
    _indexed_dkv(buf[2:], atoms, max_q, nk, capacity, heads, chunk).launch(
        grid=(tiles, cute.ceil_div(max_q, chunk), heads),
        block=(800, 1, 1),
        stream=stream,
    )


@triton.jit(do_not_specialize=["stride"])
def _qsa_reduce_dkv(
    partials: tl.tensor,
    grads: tl.tensor,
    stride: tl.tensor,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # One program per 512 channels (dK and dV each have 256 per KV
    # head). Pair successive partials and round once at the final store.
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    src = partials + offset
    pitch = stride.to(tl.int64)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(0, CHUNKS - 1, 2):
        acc += tl.load(src + i * pitch) + tl.load(src + (i + 1) * pitch)
    if CHUNKS % 2:
        acc += tl.load(src + (CHUNKS - 1) * pitch)
    tl.store(grads + offset, acc)


def dkv(
    q: Tensor,
    do: Tensor,
    cache: Tensor,
    flags: Tensor,
    ranges: Tensor,
    max_q: int,
    nk: int,
) -> tuple[Tensor, Tensor]:
    """Compute packed dK,dV with one writer per document-local key tile."""
    # Keep up to eight partials through 128K. Larger Triton scans are
    # more expensive than reducing a few extra partials on longer inputs.
    chunk = 1 << min(14, max(12, (max_q - 1).bit_length() - 3))
    heads, capacity = cache.shape[1:3]
    rows, counts, bases = inverse(flags, ranges, max_q, chunk, capacity=capacity)
    # With one query chunk each CTA owns its final gradients. Round them on
    # store, reserving private FP32 partials for the ordered multi-chunk sum.
    chunks = counts.size(1)
    shape = (2, nk, heads, q.size(-1))
    partials = q.new_empty(
        (chunks, *shape), dtype=q.dtype if chunks == 1 else torch.float32
    )
    launch(
        _launch,
        (q, do, cache, rows, counts, bases, partials, ranges),
        (max_q, nk, len(q), len(ranges), capacity),
        heads,
        chunk,
    )
    if chunks == 1:
        grads = partials[0]
    else:
        # Fuse the ordered reduction and BF16 cast. An unfused reduction
        # revisits the FP32 output on each split of a multi-GiB workspace.
        grads = q.new_empty(shape)
        _qsa_reduce_dkv[(grads.numel() // 512,)](
            partials, grads, grads.numel(), chunks, 512
        )
    return grads[0], grads[1]
