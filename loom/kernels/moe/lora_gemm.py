"""BF16 expert LoRA projections and gradients with device-resident row counts and ranks."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, warp
from torch import Tensor

from ..blockscaled_cast import _dispatch


@cute.kernel
def _gemm(
    buffers: tuple,
    groups: c.Constexpr,
    slots: c.Constexpr,
    banks: c.Constexpr,
    n: c.Constexpr,
    width: c.Constexpr,
    expand: c.Constexpr,
    wgrad: c.Constexpr,
) -> None:
    a, b, cu, ranks, out = buffers
    col, tile, group = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    # Expansions reduce over the rank. Use larger K tiles for the long reductions.
    tile_k = 32 if c.const_expr(expand and not wgrad) else 64
    if c.const_expr(wgrad):
        # dy.T @ x. One block accumulates each tile over the entire span.
        rank = ranks[group % slots]
        first, end = tile * 64, Int32(width)
        start_k, end_k = Int32(cu[group]), Int32(cu[group + 1])
        y = out + Int64(group) * width * n
        w = b
        active = (col if c.const_expr(expand) else tile) * 64 < rank
        stride = (1, 64)
    else:
        # Group g starts at floor(cu[g]/64) + g, allowing a partial last tile.
        lo, hi = Int32(0), Int32(groups)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cu[mid] // 64 + mid <= tile:
                lo = mid
            else:
                hi = mid
        start, end = Int32(cu[lo]), Int32(cu[lo + 1])
        first = start + (tile - lo - start // 64) * 64
        rank = ranks[lo % slots]
        start_k = Int32(0)
        end_k = rank if c.const_expr(expand) else Int32(width)
        y = out
        w = b + Int64(lo % banks) * n * width
        active = col * 64 < (Int32(n) if c.const_expr(expand) else rank)
        stride = (tile_k, 1)
    if first < end:
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            cute.make_layout((2, 2, 1)),
            permutation_mnk=(32, 32, 16),
        )
        thr = mma.get_slice(tid)
        acc = cute.make_rmem_tensor(thr.partition_shape_C((64, 64)), Float32)
        acc.fill(0.0)
        smem = c.memory.SmemAllocator()
        layout = cute.make_composed_layout(
            cute.make_swizzle(2 if c.const_expr(tile_k == 32) else 3, 3, 3),
            0,
            cute.make_layout((64, tile_k), stride=stride),
        )
        sa = smem.allocate_tensor(BFloat16, layout, byte_alignment=128)
        sb = smem.allocate_tensor(BFloat16, layout, byte_alignment=128)
        load = cute.make_copy_atom(cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=128)
        atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(wgrad, 4), BFloat16)
        la, lb = cute.make_tiled_copy_A(atom, mma), cute.make_tiled_copy_B(atom, mma)
        ra = thr.make_fragment_A(thr.partition_A(sa))
        rb = thr.make_fragment_B(thr.partition_B(sb))
        ta, tb = la.get_slice(tid), lb.get_slice(tid)
        valid = cute.make_rmem_tensor(cute.make_layout(8, stride=0), c.Boolean)
        vec = cute.make_layout(8)
        if active:
            cols = n if c.const_expr(wgrad or expand) else rank
            lanes = tile_k // 8
            for step in range(start_k, end_k, tile_k):
                for j in c.range_constexpr(tile_k // 16):
                    if c.const_expr(wgrad):
                        r, k = tid % 8 * 8, tid // 8 + j * 16
                    else:
                        r, k = tid // lanes + j * (128 // lanes), tid % lanes * 8
                    offset = step + k
                    for src, dst, row, stop, ld in (
                        (a, sa, first + r, end, width),
                        (w, sb, col * 64 + r, cols, n),
                    ):
                        valid[0] = (row < stop) & (offset < end_k)
                        if c.const_expr(wgrad):
                            address = src + Int64(offset) * ld + row
                        else:
                            address = src + Int64(row) * width + offset
                        shared = dst.iterator + dst.layout((r, k))
                        cute.copy(
                            load,
                            cute.make_tensor(address.align(16), vec),
                            cute.make_tensor(shared.align(16), vec),
                            pred=valid,
                        )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                cute.copy(la, ta.partition_S(sa), ta.retile(ra))
                cute.copy(lb, tb.partition_S(sb), tb.retile(rb))
                cute.arch.sync_threads()
                cute.gemm(mma, acc, ra, rb, acc)
        data = cute.make_rmem_tensor(acc.shape, BFloat16)
        data.store(acc.load().to(BFloat16))
        if c.const_expr(wgrad):
            coords = thr.partition_C(cute.make_identity_tensor((64, 64)))
            for t in c.range_constexpr(cute.size(coords)):
                i, j = coords[t]
                r = first + i if c.const_expr(not expand) else col * 64 + j
                if r >= rank:
                    data[t] = BFloat16(0.0)
        sy = smem.allocate_tensor(
            BFloat16,
            cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3),
                0,
                cute.make_layout((64, 64), stride=(64, 1)),
            ),
            byte_alignment=128,
        )
        store = cute.make_tiled_copy_C(
            cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16), mma
        )
        st = store.get_slice(tid)
        cute.copy(store, st.retile(data), st.partition_D(sy))
        cute.arch.sync_threads()
        for j in c.range_constexpr(4):
            r = tid // 8 + j * 16
            q = tid % 8 * 8
            if (first + r < end) & (col * 64 + q < n):
                src = cute.make_tensor((sy.iterator + sy.layout((r, q))).align(16), vec)
                dst = cute.make_tensor(
                    (y + Int64(first + r) * n + col * 64 + q).align(16), vec
                )
                tmp = cute.make_rmem_tensor(8, BFloat16)
                cute.autovec_copy(src, tmp)
                cute.autovec_copy(tmp, dst)


@cute.jit
def _launch(
    buffers: tuple,
    rows: Int32,
    groups: c.Constexpr,
    slots: c.Constexpr,
    banks: c.Constexpr,
    n: c.Constexpr,
    width: c.Constexpr,
    expand: c.Constexpr,
    wgrad: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    if c.const_expr(wgrad):
        grid = (cute.ceil_div(n, 64), cute.ceil_div(width, 64), groups)
    else:
        grid = (cute.ceil_div(n, 64), cute.ceil_div(rows, 64) + groups - 1, 1)
    _gemm(buffers, groups, slots, banks, n, width, expand, wgrad).launch(
        grid=grid,
        block=(128, 1, 1),
        stream=stream,
    )


def project(
    x: Tensor, bank: Tensor, cu: Tensor, ranks: Tensor, *, expand: bool
) -> Tensor:
    """Apply bank[g] to rows cu[g]:cu[g+1]. Factors have zero rank tails."""
    banks, n, k = bank.shape
    assert n % 8 == k % 8 == 0 and x.size(1) == k
    y = x.new_empty(x.size(0), n)
    _dispatch(
        _launch,
        x,
        (x.contiguous(), bank.contiguous(), cu, ranks, y),
        (cu.numel() - 1, ranks.numel(), banks, n, k, expand, False),
    )
    return y


def weight_grad(
    dy: Tensor, x: Tensor, cu: Tensor, ranks: Tensor, *, expand: bool
) -> Tensor:
    """Accumulate dy.T @ x per route group. The rank axis is last for expansions."""
    m, n = dy.size(1), x.size(1)
    assert m % 8 == n % 8 == 0
    dw = dy.new_empty((cu.numel() - 1, m, n))
    _dispatch(
        _launch,
        dw,
        (dy.contiguous(), x.contiguous(), cu, ranks, dw),
        (dw.size(0), ranks.numel(), 0, n, m, expand, True),
    )
    return dw
