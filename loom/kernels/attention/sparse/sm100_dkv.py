"""Deterministic grouped dKV products on Blackwell.

A block owns 256 records in the union of a query group's selected keys.
Each stripe covers 192 or 256 gradient channels. Two 128-row MMA
tiles share every load of Q and dO across the selected keys. The
result stays in tensor memory until all group members have contributed.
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

from loom.kernels.attention.qsa.sm100 import launch, tload, view

from .sm100 import before_sync, gather, kv_widths, load_tile


@dsl_user_op
def _op(
    dst: Int32,
    a: Int32,
    b: Int32,
    add: Int32,
    narrow: Int32,
    heads: c.Constexpr,
    W: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    desc = make_instr_desc(c.BFloat16, c.BFloat16, Float32, 128, W, Major.K, Major.MN)
    # SW128 panels. A is K-major and B is transposed. Descriptors
    # use 16-byte units with a 512-unit stride between 64x64 panels.
    short = make_instr_desc(
        c.BFloat16, c.BFloat16, Float32, 128, 128, Major.K, Major.MN
    )
    common = 2 << 61 | 1 << 46 | 64 << 32
    lines = [
        "{ .reg .b64 a,b; .reg .b32 op; .reg .pred add,tail;",
        f"setp.ne.b32 tail,$4,0; selp.b32 op,{short},{desc},tail; setp.ne.b32 add,$3,0;",
    ]
    for i in range(heads // 16):
        ad = common | 1 << 16 | i * 2
        bd = common | 512 << 16 | i * 128
        pred = "1" if i else "add"
        lines += [
            f"cvt.u64.u32 a,$1; add.u64 a,a,{hex(ad)};",
            f"cvt.u64.u32 b,$2; add.u64 b,b,{hex(bd)};",
            f"tcgen05.mma.cta_group::1.kind::f16 [$0],a,b,op,{pred};",
        ]
    lines.append("}")
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (dst, a, b, add, narrow)],
        "\n".join(lines),
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store(
    ptr: cute.Pointer,
    x: tuple,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    for i in range(len(x) // 8):
        llvm.inline_asm(
            None,
            [(ptr + i * 8).toint().ir_value()]
            + [v.ir_value() for v in x[i * 8 : i * 8 + 8]],
            "st.global.v8.f32 [$0],{$1,$2,$3,$4,$5,$6,$7,$8};",
            "l,f,f,f,f,f,f,f,f",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )


@cute.jit
def _members(masks: cute.Pointer, row: Int32, G: c.Constexpr) -> tuple[Int32, Int32]:
    # Pack active quarter indices into consecutive two-bit fields. All
    # producers and the MMA warp must walk the quarters in the same order.
    mask = view(masks, row // 256, 1)[0] & 15
    if c.const_expr(G % 16 != 0):
        # Each half must cover an integer number of four-stage barrier
        # cycles. Join adjacent quarters for groups of 8 or 24 queries.
        mask = mask | ((mask & 5) << 1) | ((mask & 10) >> 1)
    packed = Int32(0)
    n = Int32(0)
    for z in c.range_constexpr(4):
        present = (mask >> z) & 1
        packed |= (Int32(z) * present) << (n * 2)
        n += present
    return packed, n * (G // 4)


@cute.jit
def _query(packed: Int32, index: Int32, G: c.Constexpr) -> Int32:
    quarter = (packed >> ((index // (G // 4)) * 2)) & 3
    return quarter * (G // 4) + index % (G // 4)


@cute.kernel
def _grouped_dkv(
    buf: tuple,
    atoms: tuple,
    groups: Int32,
    start: Int32,
    end: Int32,
    G: c.Constexpr,
    H: c.Constexpr,
    D: c.Constexpr,
    W: c.Constexpr,
    S: c.Constexpr,
    CTAS: c.Constexpr,
) -> None:
    _, _, _, _, lookup, masks, begins, records = buf
    atq, atdy, atp, atds, tail_q, tail_dy = atoms
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    # Shared latents accumulate dS.T @ Q and P.T @ dO into the same
    # stripe. Separate K/V uses one pass per product, writing [dK | dV].
    passes = 2 if c.const_expr(D == 256) else 1
    products = 2 // passes
    stages = products * ((H + 63) // 64)
    record_width = passes * D
    span = 256 * CTAS
    # Distribute whole 256-record tiles in grid-stride order across the pass.
    # Even a single long group can occupy all SMs. The group number lives
    # alongside each tile's quarter mask, so no search or grid sync is needed.
    init = bid * 256
    offset = start
    count = min(end, view(begins, groups, 1)[0]) - start
    alloc = SmemAllocator()
    A = alloc.allocate_array(c.BFloat16, S * 16384, byte_alignment=1024)
    B = alloc.allocate_array(c.BFloat16, S * 64 * W, byte_alignment=1024)
    bars = alloc.allocate_array(Int64, S * 2 + 2)
    full, empty, done, free = bars, bars + S, bars + 2 * S, bars + 2 * S + 1
    tptr = alloc.allocate_array(Int32)
    if init < count:
        if tid == 0:
            for j in c.range_constexpr(S):
                cute.arch.mbarrier_init(full + j, 9)
                cute.arch.mbarrier_init(empty + j, 1)
            cute.arch.mbarrier_init(done, 1)
            cute.arch.mbarrier_init(free, 128)
            cute.arch.mbarrier_init_fence()
        if warp == 8:
            cute.arch.alloc_tmem(512, tptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()
        tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tptr)
        base = tmem.toint()
        # _members gives multiples of four queries. Each pass therefore
        # cycles the two slots (four for a rotary latent with two products)
        # an even number of times, so the producers can restart at phase 0.
        # Output barriers advance once per stripe across all tiles.
        # Eight lanes per warp each gather four coefficient rows. The
        # elected lane accounts for all 32 rows on the full barrier.
        if warp < 8:
            for pos in c.range(init, count, span, unroll=1):
                packed, members = _members(masks, offset + pos, G)
                for stripe in c.range_constexpr(passes):
                    for j in c.range((D // W) * members, unroll=1):
                        member = _query(packed, j % members, G)
                        keys = cute.make_rmem_tensor(4, Int32)
                        for i in c.range_constexpr(4):
                            idx = offset + pos + warp * 32 + (tid % 8) * 4 + i
                            keys[i] = view(lookup, idx * G + member, 1)[0]
                        for panel in c.range_constexpr(stages):
                            v = stripe + panel % products
                            head = (panel // products) * 64
                            ix = j * stages + panel
                            slot = ix % S
                            cute.arch.mbarrier_wait(empty + slot, ((ix // S) % 2) ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + slot, 4096
                                )
                            if (tid % 32) < 8:
                                gather(
                                    atp if v else atds,
                                    A + slot * 16384 + warp * 2048 + (tid % 32) * 256,
                                    full + slot,
                                    keys,
                                    0,
                                    1,
                                    0,
                                    head,
                                )
        # A rotary tail extends only Q. Use a narrower final dO MMA so
        # those dKV elements accumulate the dS.T @ Q term alone.
        if warp == 8:
            for pos in c.range(init, count, span, unroll=1):
                g = view(masks, (offset + pos) // 256, 1)[0] >> 4
                packed, members = _members(masks, offset + pos, G)
                for stripe in c.range_constexpr(passes):
                    for j in c.range((D // W) * members, unroll=1):
                        member = _query(packed, j % members, G)
                        col = j // members % (D // W) * W
                        for panel in c.range_constexpr(stages):
                            v = stripe + panel % products
                            head = (panel // products) * 64
                            ix = j * stages + panel
                            slot = ix % S
                            cute.arch.mbarrier_wait(empty + slot, ((ix // S) % 2) ^ 1)
                            with cute.arch.elect_one():
                                panels = Int32(W // 64)
                                if c.const_expr(D > 512 and v == 1):
                                    if col == D - W:
                                        panels = Int32((W - (D - 512)) // 64)
                                # A partial panel must stop at the end of this
                                # query. Keep the same shared-memory panel pitch.
                                active = min(64, H - head)
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + slot, panels * 128 * active
                                )
                                for i in c.range_constexpr(W // 64):
                                    if i < panels:
                                        load_tile(
                                            (atdy if v else atq)
                                            if c.const_expr(active == 64)
                                            else (tail_dy if v else tail_q),
                                            B + slot * W * 64 + i * 4096,
                                            full + slot,
                                            (g * G + member) * H + head,
                                            col + i * 64,
                                        )
        # Accumulate each output stripe in group order.
        if warp == 9:
            phase = Int32(0)
            for pos in c.range(init, count, span, unroll=1):
                _, members = _members(masks, offset + pos, G)
                for it in c.range(record_width // W, unroll=1):
                    cute.arch.mbarrier_wait(free, phase % 2 ^ 1)
                    for member in c.range(members, unroll=4 // stages):
                        for panel in c.range_constexpr(stages):
                            active = min(64, H - (panel // products) * 64)
                            ix = (it * members + member) * stages + panel
                            slot = ix % S
                            cute.arch.mbarrier_wait(full + slot, ix // S % 2)
                            tcgen05_fence_after_thread_sync()
                            with cute.arch.elect_one():
                                narrow = Int32(0)
                                if c.const_expr(D > 512):
                                    narrow = (panel & 1) * (it // (D // W - 1))
                                _op(
                                    base,
                                    (A.toint() >> 4) + slot * 2048,
                                    (B.toint() >> 4) + slot * W * 8,
                                    Int32(member * stages + panel),
                                    narrow,
                                    active,
                                    W,
                                )
                                _op(
                                    base + W,
                                    (A.toint() >> 4) + slot * 2048 + 1024,
                                    (B.toint() >> 4) + slot * W * 8,
                                    Int32(member * stages + panel),
                                    narrow,
                                    active,
                                    W,
                                )
                                cute.nvgpu.tcgen05.commit(empty + slot)
                    with cute.arch.elect_one():
                        cute.nvgpu.tcgen05.commit(done)
                    phase += 1
        # Store 32 bytes per lane so each row write fills a sector.
        if warp >= 12:
            lane = tid % 128
            phase = Int32(0)
            for pos in c.range(init, count, span, unroll=1):
                for it in c.range(record_width // W, unroll=1):
                    row = offset + pos + lane - start
                    col = it % (record_width // W) * W
                    cute.arch.mbarrier_wait(done, phase % 2)
                    tcgen05_fence_after_thread_sync()
                    for k in c.range_constexpr(2):
                        for i in c.range_constexpr(W // 32):
                            x = tload(base + k * W + i * 32, 32)
                            cute.arch.fence_view_async_tmem_op("load")
                            # Once the last fragment is in registers the next
                            # stripe can use TMEM while we issue the stores.
                            if c.const_expr(k == 1 and i == W // 32 - 1):
                                before_sync()
                                cute.arch.mbarrier_arrive(free)
                            _store(
                                records
                                + Int64(row + k * 128) * record_width
                                + col
                                + i * 32,
                                x,
                            )
                    phase += 1
        cute.arch.sync_threads()
        if warp == 8:
            cute.arch.dealloc_tmem(tmem, 512)


@cute.jit
def _atom(
    ptr: cute.Pointer, rows: Int32, n: c.Constexpr, cols: c.Constexpr
) -> cute.CopyAtom:
    g = cute.make_tensor(ptr, cute.make_layout((cols, rows), stride=(1, cols)))
    panel = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, n))
    )
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), g, panel, (64, n)
    )
    return atom


@cute.jit
def _run(
    buf: tuple,
    T: Int32,
    N: Int32,
    start: Int32,
    end: Int32,
    K: c.Constexpr,
    G: c.Constexpr,
    H: c.Constexpr,
    D: c.Constexpr,
    W: c.Constexpr,
    S: c.Constexpr,
    CTAS: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    tail = (H - 1) % 64 + 1
    value_width = min(512, D)
    atoms = (
        _atom(buf[0], T * H, 64, D),
        _atom(buf[1], T * H, 64, value_width),
        _atom(buf[2], T * K, 1, H),
        _atom(buf[3], T * K, 1, H),
        _atom(buf[0], T * H, tail, D),
        _atom(buf[1], T * H, tail, value_width),
    )
    _grouped_dkv.set_name_prefix(
        f"loom_sparse_grouped_dkv_h{H}_d{D}_g{G}",
        keep_mangled_name=False,
    )
    _grouped_dkv(buf, atoms, N // G // K, start, end, G, H, D, W, S, CTAS).launch(
        grid=(CTAS, 1, 1), block=(512, 1, 1), stream=stream
    )


def grouped_dkv(
    q: Tensor,
    dy: Tensor,
    p: Tensor,
    ds: Tensor,
    lookup: Tensor,
    masks: Tensor,
    starts: Tensor,
    records: Tensor,
    k: int,
    start: int = 0,
) -> None:
    """Write a 256-row aligned range of packed FP32 partials, including padding."""
    t, h, d = q.shape
    n, group = lookup.shape
    stride, v = kv_widths(d)
    if not 16 <= h <= 128 or h % 16:
        raise ValueError("Expected 16 to 128 heads in multiples of 16")
    if dy.shape != (t, h, v):
        raise ValueError("Expected a matching output gradient")
    if not group or group % 8 or not k or k % 256:
        raise ValueError(
            "Expected groups of eight queries and 256-aligned selector slots"
        )
    if n != ((t + group - 1) // group) * group * k or n * group >= 1 << 31:
        raise ValueError(
            "Expected one signed-int32-addressable lookup per padded query slot and member"
        )
    if masks.shape != (n // 256,) or starts.shape != (n // (group * k) + 1,):
        raise ValueError("Inconsistent packed tile metadata")
    if any(x.dtype != torch.int32 for x in (lookup, masks, starts)):
        raise ValueError("Expected int32 metadata")
    if any(x.dtype != torch.bfloat16 for x in (q, dy, p, ds)):
        raise ValueError("Expected BF16 activations and coefficients")
    if any(x.shape not in ((t * k, h), (t, k, h)) for x in (p, ds)):
        raise ValueError("Expected K-major probability and dS buffers")
    if (
        records.shape[1:] != (stride,)
        or records.dtype != torch.float32
        or start < 0
        or start % 256
        or not len(records)
        or len(records) % 256
        or start + len(records) >= 1 << 31
    ):
        raise ValueError("Expected 256-row aligned FP32 record storage")
    if not t:
        return
    # Use two 256-column stripes for 512-wide records, including [dK | dV].
    # Three 192-wide stripes leave room for a deeper
    # pipeline in shared memory when Q includes rotary channels.
    width, stages = (256, 2) if d <= 512 else (192, 4)
    # Schedule a full grid for the first pass. One block per SM is enough
    # to cover overflow in a grid-stride loop and cheap when there's none.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    launch(
        _run,
        (q, dy, p, ds, lookup, masks, starts, records),
        (len(q), len(lookup), start, start + len(records)),
        k,
        group,
        h,
        d,
        width,
        stages,
        min(len(records) // 256, sms if start else 16 * sms),
    )
