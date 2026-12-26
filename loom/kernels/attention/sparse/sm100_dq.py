"""Fused Blackwell sparse backward for dQ, probabilities and score gradients.

A CTA revisits one query's selected keys in order for up to 64 heads.
Stacking Q above dO lets a 128-row MMA share each gathered latent tile.
With separate K and V, two MMAs read different halves of the gathered rows.
After the softmax derivative, another MMA consumes the keys for dQ.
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
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from flash_attn.cute.blackwell_helpers import tcgen05_fence_after_thread_sync
from flash_attn.cute.mma_sm100_desc import Major, make_instr_desc
from torch import Tensor

from loom.kernels.attention.qsa.sm100 import launch, tload, tstore, view

from .sm100 import before_sync, gather, kv_widths, store_tile


@dsl_user_op
def _load16(
    ptr: Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> tuple:
    vals = ",".join(f"${i}" for i in range(16))
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["f32"] * 16) + ")>")
    regs = llvm.inline_asm(
        ty,
        [ptr.ir_value()],
        f"tcgen05.ld.sync.aligned.16x256b.x4.b32 {{{vals}}}, [$16];",
        "=f," * 16 + "r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), regs, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def _stmatrix(
    dst: cute.Pointer,
    frag: cute.Tensor,
    j: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    llvm.inline_asm(
        None,
        [dst.toint().ir_value()] + [frag[i + j * 4].ir_value() for i in range(4)],
        "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma(
    dst: Int32,
    ta: Int32,
    sa: Int32,
    sb: Int32,
    accumulate: Int32,
    n: c.Constexpr,
    D: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """n=32 projects [Q, dO] against a gathered tile. Wider tiles accumulate dQ."""
    dq = n > 32
    major = Major.MN if dq else Major.K
    instr = make_instr_desc(
        c.BFloat16, c.BFloat16, Float32, 64 if dq else 128, n, major, major
    )
    layout = 2 << 61 | 1 << 46 | 64 << 32
    lines = [
        "{ .reg .b64 a,b; .reg .b32 op; .reg .pred add;",
        f"mov.b32 op,{instr}; setp.ne.b32 add,$4,0;",
    ]
    for k in range(2 if dq else D // 16):
        # SMEM uses 128-byte swizzled panels. The [Q;dO] stack and
        # KV advance by 128 rows and 32 rows per panel respectively.
        if dq:
            ad = bd = layout | 256 << 16 | (k * 128)
        else:
            ad = layout | 1 << 16 | (max(0, k // 4 - 6) * 1024 + k % 4 * 2)
            bd = layout | 1 << 16 | (k // 4 * 256 + k % 4 * 2)
        if not dq and k < 24:
            src = f"[$1+{k * 8}]"
        else:
            lines.append(f"cvt.u64.u32 a,$2; add.u64 a,a,{hex(ad)};")
            src = "a"
        lines.append(f"cvt.u64.u32 b,$3; add.u64 b,b,{hex(bd)};")
        pred = "1" if k else "add"
        op = "mma.ws" if dq else "mma"
        suffix = ",0" if dq else ""
        lines.append(
            f"tcgen05.{op}.cta_group::1.kind::f16 [$0],{src},b,op,{pred}{suffix};"
        )
    lines.append("}")
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (dst, ta, sa, sb, accumulate)],
        "\n".join(lines),
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _load_head(row: Int32, head: Int32, H: c.Constexpr) -> Int32:
    # Keep all lanes participating in TMEM instructions in a partial tile.
    # The extra heads reuse the last valid input and never reach global memory.
    if c.const_expr(H % 64):
        head = min(head, H - 1)
    return row * H + head


@cute.jit
def _stage_q(
    q: cute.Pointer,
    dy: cute.Pointer,
    sq: cute.Pointer,
    tm: Int32,
    h: Int32,
    r: Int32,
    D: c.Constexpr,
    V: c.Constexpr,
) -> None:
    # Columns 288:480 of TMEM hold up to 384 channels for all 128 rows.
    addr = (q + h * D).toint() if r % 32 < 16 else (dy + h * V).toint()
    base = cute.make_ptr(c.BFloat16, addr, c.AddressSpace.gmem, assumed_align=16)
    for i in c.range_constexpr(D // 64):
        frag = cute.make_rmem_tensor(64, c.BFloat16)
        if c.const_expr(i < 8):
            cute.autovec_copy(view(base, Int32(i * 64), 64), frag)
        else:
            frag.fill(0)
            if r % 32 < 16:
                cute.autovec_copy(view(base, Int32(i * 64), 64), frag)
        if c.const_expr(i < 6):
            tstore(tm + 288 + i * 32, cute.recast_tensor(frag, Int32))
        else:
            for j in c.range_constexpr(8):
                off = (i - 6) * 8192 + r * 64 + ((r % 8) ^ j) * 8
                cute.autovec_copy(
                    view(frag.iterator, Int32(j * 8), 8), view(sq, off, 8)
                )
    cute.arch.fence_view_async_shared()
    cute.arch.fence_view_async_tmem_op("store")
    before_sync()


@cute.jit
def _write_dq(
    dq: cute.Pointer,
    base: Int32,
    row: Int32,
    head: Int32,
    half: Int32,
    H: c.Constexpr,
    D: c.Constexpr,
) -> None:
    # Each 256-column tile is split over two sets of 64 lanes. Batch
    # independent TMEM loads before waiting for the fragments.
    batch = 3 if c.const_expr(D % 256) else 4
    h = row * H + head
    for k in c.range_constexpr(D // (64 * batch)):
        loads = [
            tload(base + (k * batch + u) * 32, 32) for u in c.range_constexpr(batch)
        ]
        cute.arch.fence_view_async_tmem_op("load")
        for u in c.range_constexpr(batch):
            i = k * batch + u
            frag = cute.make_rmem_tensor(32, c.BFloat16)
            for j in c.range_constexpr(32):
                frag[j] = c.BFloat16(loads[u][j])
            if c.const_expr(i < 8):
                dst = h * D + (i // 4) * 256 + half * 128 + i % 4 * 32
            else:
                dst = h * D + 512 + half * 32
            if c.const_expr(H % 64 == 0) or head < H:
                cute.autovec_copy(frag, view(dq, dst, 32))
    before_sync()


@cute.jit
def _prob_and_grad(
    s: tuple,
    dp: tuple,
    lse: tuple,
    delta: tuple,
    scale: c.Constexpr,
    bits: Int32,
    full: c.Constexpr,
    probs: cute.Tensor,
    ds: cute.Tensor,
) -> None:
    # A lane holds two adjacent keys at two heads in each eight-key group.
    # Use packed FP32 math and skip bit tests for wholly valid tiles.
    log2e = Float32(1.4426950408889634)
    for i in c.range_constexpr(0, 16, 2):
        h = (i // 2) % 2
        z = (s[i] * scale - lse[h], s[i + 1] * scale - lse[h])
        logs = cute.arch.mul_packed_f32x2(z, (log2e, log2e))
        pa = cute.math.exp2(logs[0], fastmath=True)
        pb = cute.math.exp2(logs[1], fastmath=True)
        if c.const_expr(not full):
            k = i // 4 * 8
            pa = pa if (bits >> k) & 1 else Float32(0)
            pb = pb if (bits >> k) & 2 else Float32(0)
        diff = cute.arch.sub_packed_f32x2((dp[i], dp[i + 1]), (delta[h], delta[h]))
        prod = cute.arch.mul_packed_f32x2(diff, (pa, pb))
        g = cute.arch.mul_packed_f32x2(prod, (Float32(scale), Float32(scale)))
        probs[i] = c.BFloat16(pa)
        probs[i + 1] = c.BFloat16(pb)
        ds[i] = c.BFloat16(g[0])
        ds[i + 1] = c.BFloat16(g[1])


@cute.kernel
def _kernel(
    buf: tuple,
    atom: cute.CopyAtom,
    wp: cute.CopyAtom,
    wd: cute.CopyAtom,
    width: Int32,
    H: c.Constexpr,
    D: c.Constexpr,
    V: c.Constexpr,
    KV: c.Constexpr,
    scale: c.Constexpr,
) -> None:
    q, kv, ids, lse, dy, out, p, ds, dq = buf
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    # Adjacent head panels revisit the same query's selected KV rows.
    bid, _, _ = cute.arch.block_idx()
    panels = (H + 63) // 64
    row = bid // panels
    first = (bid % panels) * 64
    alloc = SmemAllocator()
    # Each of four stages holds 32 KV rows. The first 384 stacked
    # Q/dO channels live in TMEM, the rest follow KV in shared memory.
    # Four pairs of 32 x 64 BF16 matrices hold probabilities and dS.
    kv_stage = 32 * KV
    stack = 128 * (D - 384) if c.const_expr(D > 384) else 0
    # Separate K/V needs two score tiles. The shorter Q/dO stack ends at
    # column 416, leaving room for both in the same TMEM allocation.
    dp_col = 448 if c.const_expr(KV > D) else 480
    sk = alloc.allocate_array(
        c.BFloat16, 4 * kv_stage + stack + 4 * 4096, byte_alignment=1024
    )
    sq = sk + 4 * kv_stage
    sp = sq + stack
    partial = cute.make_tensor(alloc.allocate_array(Float32, 64), cute.make_layout(64))
    bars = alloc.allocate_array(Int64, 16)
    dreduced = bars + 15
    full, consumed = bars, bars + 4
    ready, read, prob, qready = bars + 8, bars + 9, bars + 10, bars + 14
    tptr = alloc.allocate_array(Int32)
    stop = cute.make_tensor(alloc.allocate_array(Int32, 8), cute.make_layout(8))
    if warp < 8:
        last = Int32(0)
        for i in c.range((width + 255) // 256, unroll=4):
            n = i * 256 + tid
            idx = view(ids, row * width + min(n, width - 1), 1)[0]
            if cute.arch.vote_any_sync((n < width) & (idx >= 0)):
                last = i * 8 + warp
        with cute.arch.elect_one():
            stop[warp] = last
    if tid == 0:
        for i in c.range_constexpr(4):
            cute.arch.mbarrier_init(full + i, 8)
            # One dQ MMA commit and one TMA writer release each stage.
            cute.arch.mbarrier_init(consumed + i, 2)
        for i in c.range_constexpr(4):
            cute.arch.mbarrier_init(prob + i, 128)
        cute.arch.mbarrier_init(ready, 1)
        cute.arch.mbarrier_init(dreduced, 128)
        cute.arch.mbarrier_init(read, 128)
        cute.arch.mbarrier_init(qready, 128)
        cute.arch.mbarrier_init_fence()
    if warp == 12:
        cute.arch.alloc_tmem(512, tptr)
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.sync_threads()
    tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tptr)
    base = tmem.toint()
    steps = Int32(1)
    for i in c.range_constexpr(8):
        steps = max(steps, stop[i] + 1)
    # Eight producers each gather four KV rows, covering one 32-key tile.
    if warp < 8:
        for t in c.range(steps, unroll=8):
            slot = t % 4
            keys = cute.make_rmem_tensor(4, Int32)
            for i in c.range_constexpr(4):
                keys[i] = view(ids, row * width + 32 * t + warp * 4 + i, 1)[0]
            cute.arch.mbarrier_wait(consumed + slot, ((t // 4) % 2) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + slot, 4 * KV * 2)
                gather(
                    atom,
                    sk + slot * kv_stage + warp * 256,
                    full + slot,
                    keys,
                    0,
                    KV // 64,
                    2048,
                )
    # QK and dP advance one tile ahead of dQ.
    if warp == 12:
        cute.arch.mbarrier_wait(qready, 0)
        for t in c.range(steps + 1, unroll=2):
            if t < steps:
                slot = t % 4
                cute.arch.mbarrier_wait(read, (t % 2) ^ 1)
                cute.arch.mbarrier_wait(full + slot, (t // 4) % 2)
                tcgen05_fence_after_thread_sync()
                with cute.arch.elect_one():
                    # Shared latents produce QK and dO·V in one MMA. For
                    # [K,V], keep only the Q rows of the first product and
                    # the dO rows of the second. Each panel spans 32 keys.
                    for i in c.range_constexpr(KV // D):
                        _mma(
                            base + 480 - i * 32,
                            base + 288,
                            sq.toint() >> 4,
                            (sk.toint() >> 4)
                            + slot * (kv_stage // 8)
                            + i * (32 * D // 8),
                            Int32(0),
                            32,
                            D,
                        )
                    cute.nvgpu.tcgen05.commit(ready)
            if t > 0:
                prev = t - 1
                slot = prev % 4
                cute.arch.mbarrier_wait(prob + prev % 4, (prev // 4) % 2)
                tcgen05_fence_after_thread_sync()
                with cute.arch.elect_one():
                    for i in c.range_constexpr((D + 255) // 256):
                        n = 256 if c.const_expr(i < 2) else 64
                        _mma(
                            base + i * 128,
                            base,
                            (sp.toint() >> 4) + (prev % 4) * 512 + 256,
                            (sk.toint() >> 4) + slot * (kv_stage // 8) + i * 1024,
                            prev,
                            n,
                            D,
                        )
                    cute.nvgpu.tcgen05.commit(consumed + slot)
    if warp >= 8 and warp < 12:
        r = tid - 256
        # Pair Q and dO in the lower and upper 16 rows of each warp.
        head = r % 16 + (r // 32) * 16
        h = _load_head(row, first + head, H)
        tm = base + (warp % 4) * (32 << 16)
        _stage_q(q, dy, sq, tm, h, r, D, V)
        cute.arch.mbarrier_arrive(qready)
        h0 = (r // 32) * 16 + (r % 32) // 4
        ls0 = view(lse, _load_head(row, first + h0, H), 1)[0]
        ls1 = view(lse, _load_head(row, first + h0 + 8, H), 1)[0]
        cute.arch.mbarrier_wait(dreduced, 0)
        d0 = partial[h0]
        d1 = partial[h0 + 8]
        for t in c.range(steps, unroll=1):
            idx = view(ids, row * width + t * 32 + tid % 32, 1)[0]
            mask = cute.arch.vote_ballot_sync(idx >= 0)
            cute.arch.mbarrier_wait(ready, t % 2)
            tcgen05_fence_after_thread_sync()
            s = _load16(tm + 480)
            dp = _load16(tm + dp_col + (16 << 16))
            cute.arch.fence_view_async_tmem_op("load")
            before_sync()
            cute.arch.mbarrier_arrive(read)
            stage = sp + (t % 4) * 4096
            prf = cute.make_rmem_tensor(16, c.BFloat16)
            grad = cute.make_rmem_tensor(16, c.BFloat16)
            bits = mask >> ((r % 4) * 2)
            if mask == -1:
                _prob_and_grad(
                    s, dp, (ls0, ls1), (d0, d1), scale, bits, True, prf, grad
                )
            else:
                _prob_and_grad(
                    s, dp, (ls0, ls1), (d0, d1), scale, bits, False, prf, grad
                )
            for j in c.range_constexpr(2):
                k0 = r % 8 + (r % 32 // 16) * 8 + j * 16
                col0 = r // 32 * 16 + (r // 8 % 2) * 8
                ptr = stage + k0 * 64 + (col0 ^ (r % 8 * 8))
                _stmatrix(ptr, cute.recast_tensor(prf, Int32), j)
                _stmatrix(ptr + 2048, cute.recast_tensor(grad, Int32), j)
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(prob + t % 4)
        cute.arch.mbarrier_wait(consumed + (steps - 1) % 4, ((steps - 1) // 4) % 2)
        tcgen05_fence_after_thread_sync()
        _write_dq(dq, base, row, first + r % 64, r // 64, H, D)
    # Compute delta = sum(O * dO) while staging the first tile. The
    # first of these four warps then drains P and dS to global memory.
    if warp >= 13:
        r = tid - 416
        for step in c.range(4, unroll=1):
            h = _load_head(row, first + step * 16 + r // 8, H)
            subtotal = Float32(0)
            for i in c.range_constexpr(V // 64):
                off = h * V + i * 64 + (r % 8) * 8
                a = cute.make_rmem_tensor(8, c.BFloat16)
                b = cute.make_rmem_tensor(8, c.BFloat16)
                cute.autovec_copy(view(out, off, 8), a)
                cute.autovec_copy(view(dy, off, 8), b)
                prod = a.load().to(Float32) * b.load().to(Float32)
                subtotal += prod.reduce(cute.ReductionOp.ADD, 0.0, 0)
            for log in c.range_constexpr(3):
                subtotal += cute.arch.shuffle_sync_bfly(subtotal, offset=1 << log)
            if r % 8 == 0:
                partial[step * 16 + r // 8] = subtotal
        cute.arch.mbarrier_arrive(dreduced)
    if warp == 13:
        for t in c.range(steps, unroll=2):
            cute.arch.mbarrier_wait(prob + t % 4, (t // 4) % 2)
            stage = sp + (t % 4) * 4096
            with cute.arch.elect_one():
                store_tile(wp, stage, row * width + t * 32, first)
                store_tile(wd, stage + 2048, row * width + t * 32, first)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.mbarrier_arrive(consumed + t % 4)
    cute.arch.sync_threads()
    if warp == 12:
        cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _run(
    buf: tuple,
    t: Int32,
    width: Int32,
    rows: Int32,
    H: c.Constexpr,
    D: c.Constexpr,
    V: c.Constexpr,
    KV: c.Constexpr,
    num: c.Constexpr,
    den: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    gk = cute.make_tensor(buf[1], cute.make_layout((KV, rows), stride=(1, KV)))
    panel = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 1))
    )
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), gk, panel, (64, 1)
    )
    # TMA discards columns past H even when the last tile is partial.
    layout = cute.make_layout((H, t * width), stride=(1, H))
    transfer = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 32))
    )
    wp, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(),
        cute.make_tensor(buf[6], layout),
        transfer,
        (64, 32),
    )
    wd, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(),
        cute.make_tensor(buf[7], layout),
        transfer,
        (64, 32),
    )
    _kernel.set_name_prefix(f"loom_sparse_dq_h{H}_d{D}", keep_mangled_name=False)
    _kernel(buf, atom, wp, wd, width, H, D, V, KV, num / den).launch(
        grid=(t * ((H + 63) // 64), 1, 1), block=(544, 1, 1), stream=stream
    )


def prob_dq(
    q: Tensor,
    kv: Tensor,
    ids: Tensor,
    lse: Tensor,
    dy: Tensor,
    out: Tensor,
    scale: float,
    probs: Tensor,
    ds: Tensor,
    dq: Tensor,
) -> None:
    """Write dQ and the selected entries of K-major P and dS.

    For 256-wide queries, KV rows contain a key followed by a value.
    For 512/576-wide queries, the first 512 key channels are the value.
    Callers must only read probabilities and dS where IDs are nonnegative.
    All-invalid trailing tiles are skipped. IDs may have extra padded rows.
    """
    t, h, d = q.shape
    kv_width, v = kv_widths(d)
    if (
        kv.ndim != 2
        or kv.size(1) != kv_width
        or not len(kv)
        or ids.ndim != 2
        or len(ids) < t
    ):
        raise ValueError("Expected matching KV rows and at least T rows of IDs")
    k = ids.size(1)
    if not 16 <= h <= 128 or h % 16 or k % 32 or not k:
        raise ValueError(
            "Expected 16 to 128 heads in multiples of 16 and selector width divisible by 32"
        )
    if lse.shape != (t, h) or dy.shape != (t, h, v) or dq.shape != q.shape:
        raise ValueError("Inconsistent score metadata or gradient shapes")
    if out.shape != dy.shape or out.dtype != q.dtype:
        raise ValueError("Expected a matching output for fused delta")
    if ids.dtype != torch.int32 or lse.dtype != torch.float32:
        raise ValueError("Expected int32 IDs and FP32 LSE")
    if any(x.dtype != torch.bfloat16 for x in (q, kv, dy, dq, probs, ds)):
        raise ValueError("Expected BF16 activations, probabilities and gradients")
    if any(x.shape not in ((t * k, h), (t, k, h)) for x in (probs, ds)):
        raise ValueError("Expected contiguous K-major probability and dS buffers")
    if max(q.numel(), kv.numel(), probs.numel()) >= (1 << 31):
        raise ValueError("Each buffer must fit in signed int32 offsets")
    if t:
        launch(
            _run,
            (q, kv, ids, lse, dy, out, probs, ds, dq),
            (t, k, len(kv)),
            h,
            d,
            v,
            kv_width,
            *scale.as_integer_ratio(),
        )
