"""Pre-planned all-SM PDL-overlapped deterministic Sparse MLA backward for SM100/SM103.

Replaces cuDNN's per-wave ``rank_setup_a`` / ``rank_setup_b`` launches (~444
extra launches per layer) with a single zero-SMEM parallel wave pre-planner
followed by cuDNN's SM100 tcgen05 backward mainloop with 2-parity dense planes
and hardware PDL overlap, plus a deterministic ascending-(wave, ordinal)
overflow fold and column-unpermuting plane fold.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import tempfile
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass as c
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from torch import Tensor

from loom.kernels.triton_utils import next_power_of_2

_W4_WORK_MASK = 0x000FFFFF
_W4_ENQ_BIT = 0x40000000
_W4_DUP_BIT = 0x80000000
_FRESH_FLAG = 1 << 30
_DEFAULT_PLANES = 8
# Waves executed per overflow-buffer reuse window. All waves are still planned
# in one parallel all-SM launch; each window reuses the same small ovf_buf.
_DEFAULT_EXEC_CHUNK_WAVES = 32


@cute.jit
def _view(ptr: cute.Pointer, off: Int64, n: c.Constexpr) -> cute.Tensor:
    return cute.make_tensor(ptr + off, cute.make_layout(n))


@dsl_user_op
def _atom_add_rlx_i32(
    ptr: cute.Pointer, val: Int32, *, loc: Any = None, ip: Any = None
) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [ptr.toint().ir_value(), val.ir_value()],
        "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _atom_min_rlx_i32(
    ptr: cute.Pointer, val: Int32, *, loc: Any = None, ip: Any = None
) -> None:
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value(), val.ir_value()],
        "red.relaxed.gpu.global.min.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_or_u32(
    ptr: cute.Pointer, val: Uint32, *, loc: Any = None, ip: Any = None
) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [ptr.toint().ir_value(), val.ir_value()],
        "atom.relaxed.gpu.global.or.b32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _atom_add_u64(
    ptr: cute.Pointer, val: Int64, *, loc: Any = None, ip: Any = None
) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [ptr.toint().ir_value(), val.ir_value()],
        "atom.relaxed.gpu.global.add.u64 $0, [$1], $2;",
        "=l,l,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def _popc_u32(val: Uint32, *, loc: Any = None, ip: Any = None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [val.ir_value()],
        "popc.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ballot_u32(pred_i32: Int32, *, loc: Any = None, ip: Any = None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [pred_i32.ir_value()],
        "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, -1; }",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _ld_v4_u32(
    ptr: cute.Pointer, *, loc: Any = None, ip: Any = None
) -> tuple[Uint32, ...]:
    ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        ty,
        [ptr.toint().ir_value()],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_zero_v4_u32(ptr: cute.Pointer, *, loc: Any = None, ip: Any = None) -> None:
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value()],
        "st.global.v4.u32 [$0], {0, 0, 0, 0};",
        "l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_idx_i32(
    val: Int32, src_lane: Int32, *, loc: Any = None, ip: Any = None
) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [val.ir_value(), src_lane.ir_value()],
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _shfl_up_i32(
    val: Int32, delta: c.Constexpr, *, loc: Any = None, ip: Any = None
) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [val.ir_value()],
        f"shfl.sync.up.b32 $0, $1, {delta}, 0, -1;",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@cute.jit
def _rank_in_148bit(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, w4_work: Uint32, ordinal: Int32
) -> Int32:
    word_idx = ordinal >> 5
    bit_idx = ordinal & 31
    below_mask = (Uint32(1) << Uint32(bit_idx)) - Uint32(1)
    r = Int32(0)
    if word_idx == 0:
        r = _popc_u32(w0 & below_mask)
    elif word_idx == 1:
        r = _popc_u32(w0) + _popc_u32(w1 & below_mask)
    elif word_idx == 2:
        r = _popc_u32(w0) + _popc_u32(w1) + _popc_u32(w2 & below_mask)
    elif word_idx == 3:
        r = _popc_u32(w0) + _popc_u32(w1) + _popc_u32(w2) + _popc_u32(w3 & below_mask)
    else:
        r = (
            _popc_u32(w0)
            + _popc_u32(w1)
            + _popc_u32(w2)
            + _popc_u32(w3)
            + _popc_u32(w4_work & below_mask)
        )
    return r


@cute.jit
def _warp_alloc_pair(
    counter_i64_ptr: cute.Pointer, n_recs: Int32, n_keys: Int32, lane: Int32
) -> tuple[Int32, Int32]:
    inc_r = n_recs
    inc_k = n_keys
    for step in c.range_constexpr(5):
        off = 1 << step
        pr = _shfl_up_i32(inc_r, off)
        pk = _shfl_up_i32(inc_k, off)
        if lane >= Int32(off):
            inc_r = inc_r + pr
            inc_k = inc_k + pk
    tot_r = _shfl_idx_i32(inc_r, Int32(31))
    tot_k = _shfl_idx_i32(inc_k, Int32(31))
    base_lo = Int32(0)
    base_hi = Int32(0)
    if lane == Int32(31):
        if (tot_r + tot_k) > Int32(0):
            packed = Int64(tot_r) + (Int64(tot_k) << Int64(32))
            old = _atom_add_u64(counter_i64_ptr, packed)
            base_lo = Int32(old & Int64(0xFFFFFFFF))
            base_hi = Int32((old >> Int64(32)) & Int64(0xFFFFFFFF))
    base_r = _shfl_idx_i32(base_lo, Int32(31)) + inc_r - n_recs
    base_k = _shfl_idx_i32(base_hi, Int32(31)) + inc_k - n_keys
    return base_r, base_k


@cute.kernel
def _plan_waves_sm100(
    buf: tuple[cute.Pointer, ...],
    total_q: Int32,
    skv: Int32,
    topk: Int32,
    total_waves: Int32,
    exec_chunk_waves: Int32,
    ev_cap_chunk: Int32,
    wave_ctas: Int32,
    n_plan_slots: Int32,
    plane_row_base: Int32,
    num_planes: c.Constexpr,
) -> None:
    """Zero-SMEM parallel wave pre-planner across all strided waves."""
    (
        idx_ptr,
        row_bits_ptr,
        touched_keys_ptr,
        touched_cnt_ptr,
        ovf_base_ptr,
        dest_code_ptr,
        ev_key_wave_ptr,
        ev_meta_ptr,
        first_wave_ptr,
        chunk_alloc_i64_ptr,
    ) = buf
    slot, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = tid >> 5
    lane = tid & 31

    rb_base = Int64(slot) * Int64(skv) * Int64(8)
    tk_base = Int64(slot) * Int64(skv)
    ob_base = Int64(slot) * Int64(skv)
    chunks_per_row = cute.ceil_div(topk, 32)
    total_chunks = wave_ctas * chunks_per_row
    p_rows_one = Int32(num_planes) * skv
    ovf_row_base = plane_row_base + Int32(2) * p_rows_one

    wl = slot
    while wl < total_waves:
        c_idx = wl // exec_chunk_waves
        ev_chunk_base = Int64(c_idx) * Int64(ev_cap_chunk)
        alloc_ptr = chunk_alloc_i64_ptr + c_idx
        w_par = wl & Int32(1)
        par_row_off = w_par * p_rows_one
        if tid == 0:
            _view(touched_cnt_ptr, Int64(slot), 1)[0] = Int32(0)
        cute.arch.sync_threads()

        ci = warp
        while ci < total_chunks:
            ord_i = ci // chunks_per_row
            k_slot = (ci - ord_i * chunks_per_row) * 32 + lane
            q_loc = ord_i * total_waves + wl
            need_enq = Int32(0)
            enq_kid = Int32(0)
            if q_loc < total_q and k_slot < topk:
                kid = _view(idx_ptr, Int64(q_loc) * topk + k_slot, 1)[0]
                if kid >= Int32(0) and kid < skv:
                    w_word = ord_i >> 5
                    bit = Uint32(1) << Uint32(ord_i & 31)
                    key_rb = row_bits_ptr + rb_base + Int64(kid) * 8
                    if w_word == 4:
                        old = _atom_or_u32(key_rb + 4, bit | Uint32(_W4_ENQ_BIT))
                        if (old & bit) != Uint32(0):
                            _atom_or_u32(key_rb + 4, Uint32(_W4_DUP_BIT))
                        elif (old & Uint32(_W4_ENQ_BIT)) == Uint32(0):
                            need_enq = Int32(1)
                            enq_kid = kid
                    else:
                        old = _atom_or_u32(key_rb + w_word, bit)
                        if (old & bit) != Uint32(0):
                            _atom_or_u32(key_rb + 4, Uint32(_W4_DUP_BIT))
                        elif old == Uint32(0):
                            enq = _atom_or_u32(key_rb + 4, Uint32(_W4_ENQ_BIT))
                            if (enq & Uint32(_W4_ENQ_BIT)) == Uint32(0):
                                need_enq = Int32(1)
                                enq_kid = kid
            em = _ballot_u32(need_enq)
            if em != Uint32(0):
                ecnt_w = _popc_u32(em)
                ebase = Int32(0)
                if lane == 0:
                    ebase = _atom_add_rlx_i32(touched_cnt_ptr + slot, ecnt_w)
                ebase = _shfl_idx_i32(ebase, Int32(0))
                if need_enq != Int32(0):
                    erank = _popc_u32(em & ((Uint32(1) << Uint32(lane)) - Uint32(1)))
                    _view(touched_keys_ptr, tk_base + ebase + erank, 1)[0] = enq_kid
            ci = ci + Int32(16)

        cute.arch.sync_threads()

        ntouch = _view(touched_cnt_ptr, Int64(slot), 1)[0]
        ntouch_aligned = ((ntouch + Int32(31)) >> 5) << 5
        ti = tid
        while ti < ntouch_aligned:
            my_recs = Int32(0)
            my_evs = Int32(0)
            tk = Int32(0)
            if ti < ntouch:
                tk = _view(touched_keys_ptr, tk_base + ti, 1)[0]
                w0, w1, w2, w3 = _ld_v4_u32(row_bits_ptr + rb_base + Int64(tk) * 8)
                w4 = _view(row_bits_ptr, rb_base + Int64(tk) * 8 + 4, 1)[0]
                w4_work = w4 & Uint32(_W4_WORK_MASK)
                dup_flag = w4 & Uint32(_W4_DUP_BIT)
                deg = (
                    _popc_u32(w0)
                    + _popc_u32(w1)
                    + _popc_u32(w2)
                    + _popc_u32(w3)
                    + _popc_u32(w4_work)
                )
                if dup_flag != Uint32(0):
                    total_occ = Int32(0)
                    for oi in c.range(wave_ctas, unroll=1):
                        if (
                            (
                                _view(
                                    row_bits_ptr, rb_base + Int64(tk) * 8 + (oi >> 5), 1
                                )[0]
                                >> Uint32(oi & 31)
                            )
                            & Uint32(1)
                        ) != Uint32(0):
                            ql_o = oi * total_waves + wl
                            for ks in c.range(topk, unroll=1):
                                if _view(idx_ptr, Int64(ql_o) * topk + ks, 1)[0] == tk:
                                    total_occ = total_occ + Int32(1)
                    my_recs = total_occ
                    my_evs = Int32(1)
                else:
                    p_hit = deg if deg < Int32(num_planes) else Int32(num_planes)
                    for rp in c.range(p_hit, unroll=1):
                        _atom_min_rlx_i32(
                            first_wave_ptr
                            + Int64(par_row_off)
                            + Int64(rp) * Int64(skv)
                            + tk,
                            wl,
                        )
                    if deg > Int32(num_planes):
                        my_recs = deg - Int32(num_planes)
                        my_evs = Int32(1)
                    else:
                        _view(ovf_base_ptr, ob_base + tk, 1)[0] = Int32(-1)
            rec0, ev_id = _warp_alloc_pair(alloc_ptr, my_recs, my_evs, lane)
            if my_evs > Int32(0):
                _view(ovf_base_ptr, ob_base + tk, 1)[0] = rec0
                if ev_id < ev_cap_chunk:
                    ev_off = ev_chunk_base + Int64(ev_id)
                    _view(ev_key_wave_ptr, ev_off, 1)[0] = (
                        Int64(tk) << Int64(16)
                    ) | Int64(wl)
                    _view(ev_meta_ptr, ev_off * 2 + 0, 1)[0] = rec0
                    _view(ev_meta_ptr, ev_off * 2 + 1, 1)[0] = my_recs
            ti = ti + Int32(512)

        cute.arch.sync_threads()

        ci = warp
        while ci < total_chunks:
            ord_i = ci // chunks_per_row
            k_slot = (ci - ord_i * chunks_per_row) * 32 + lane
            q_loc = ord_i * total_waves + wl
            if q_loc < total_q and k_slot < topk:
                kid = _view(idx_ptr, Int64(q_loc) * topk + k_slot, 1)[0]
                code = Int32(-1)
                if kid >= Int32(0) and kid < skv:
                    w0, w1, w2, w3 = _ld_v4_u32(row_bits_ptr + rb_base + Int64(kid) * 8)
                    w4 = _view(row_bits_ptr, rb_base + Int64(kid) * 8 + 4, 1)[0]
                    if (w4 & Uint32(_W4_DUP_BIT)) != Uint32(0):
                        obase = _view(ovf_base_ptr, ob_base + kid, 1)[0]
                        r_dup = Int32(0)
                        for oi in c.range(ord_i, unroll=1):
                            if (
                                (
                                    _view(
                                        row_bits_ptr,
                                        rb_base + Int64(kid) * 8 + (oi >> 5),
                                        1,
                                    )[0]
                                    >> Uint32(oi & 31)
                                )
                                & Uint32(1)
                            ) != Uint32(0):
                                ql_o = oi * total_waves + wl
                                for ks in c.range(topk, unroll=1):
                                    if (
                                        _view(idx_ptr, Int64(ql_o) * topk + ks, 1)[0]
                                        == kid
                                    ):
                                        r_dup = r_dup + Int32(1)
                        for ks in c.range(k_slot, unroll=1):
                            if _view(idx_ptr, Int64(q_loc) * topk + ks, 1)[0] == kid:
                                r_dup = r_dup + Int32(1)
                        code = (ovf_row_base + obase + r_dup) | Int32(_FRESH_FLAG)
                    else:
                        rank = _rank_in_148bit(
                            w0, w1, w2, w3, w4 & Uint32(_W4_WORK_MASK), ord_i
                        )
                        if rank < Int32(num_planes):
                            code = plane_row_base + par_row_off + rank * skv + kid
                        else:
                            obase = _view(ovf_base_ptr, ob_base + kid, 1)[0]
                            code = (
                                ovf_row_base + obase + (rank - Int32(num_planes))
                            ) | Int32(_FRESH_FLAG)
                _view(dest_code_ptr, Int64(q_loc) * topk + k_slot, 1)[0] = code
            ci = ci + Int32(16)

        cute.arch.sync_threads()

        ti = tid
        while ti < ntouch:
            tk = _view(touched_keys_ptr, tk_base + ti, 1)[0]
            _st_zero_v4_u32(row_bits_ptr + rb_base + Int64(tk) * 8)
            _view(row_bits_ptr, rb_base + Int64(tk) * 8 + 4, 1)[0] = Uint32(0)
            ti = ti + Int32(512)
        cute.arch.sync_threads()

        wl = wl + n_plan_slots


@cute.jit
def _launch_plan_sm100(
    buf: tuple[cute.Pointer, ...],
    total_q: Int32,
    skv: Int32,
    topk: Int32,
    total_waves: Int32,
    exec_chunk_waves: Int32,
    ev_cap_chunk: Int32,
    wave_ctas: Int32,
    n_plan_slots: Int32,
    plane_row_base: Int32,
    num_planes: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _plan_waves_sm100(
        buf,
        total_q,
        skv,
        topk,
        total_waves,
        exec_chunk_waves,
        ev_cap_chunk,
        wave_ctas,
        n_plan_slots,
        plane_row_base,
        num_planes,
    ).launch(grid=(n_plan_slots, 1, 1), block=(512, 1, 1), stream=stream)


@triton.jit
def _tag_fresh_kernel(
    DestCodeIn: tl.tensor,
    DestCodeOut: tl.tensor,
    FirstWave: tl.tensor,
    chunk_q: int,
    w_global_base: int,
    chunk_waves: int,
    topk: int,
    plane_row_base: int,
    total_plane_rows: int,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    total_slots = chunk_q.to(tl.int64) * topk
    mask = offs < total_slots
    code = tl.load(DestCodeIn + offs, mask=mask, other=-1)
    rel = code - plane_row_base
    is_plane = (rel >= 0) & (rel < total_plane_rows)
    q_loc = offs // topk
    pw_global = w_global_base + (q_loc % chunk_waves)
    fw = tl.load(FirstWave + tl.where(is_plane, rel, 0), mask=mask & is_plane, other=-1)
    tagged = tl.where(is_plane & (fw == pw_global), code | (1 << 30), code)
    tl.store(DestCodeOut + offs, tagged, mask=mask)


@triton.jit
def _fold_ovf_seg_kernel(
    SortedKeyWave: tl.tensor,
    Perm: tl.tensor,
    EvMeta: tl.tensor,
    OvfBuf: tl.tensor,
    PartialOut: tl.tensor,
    KeyStarts: tl.tensor,
    KeyEnds: tl.tensor,
    SEG_SPLIT: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    uk = tl.program_id(0)
    seg = tl.program_id(1)
    st = tl.load(KeyStarts + uk)
    ed = tl.load(KeyEnds + uk)
    cnt = ed - st
    chunk = (cnt + SEG_SPLIT - 1) // SEG_SPLIT
    s0 = st + seg * chunk
    s1 = tl.minimum(ed, s0 + chunk)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for ei in range(s0, s1):
        orig_idx = tl.load(Perm + ei).to(tl.int64)
        rec0 = tl.load(EvMeta + orig_idx * 2 + 0).to(tl.int64)
        ecnt = tl.load(EvMeta + orig_idx * 2 + 1)
        for ri in range(0, ecnt):
            acc = acc + tl.load(OvfBuf + (rec0 + ri) * D + offs, mask=mask, other=0.0)
    tl.store(
        PartialOut + (uk.to(tl.int64) * SEG_SPLIT + seg) * D + offs, acc, mask=mask
    )


@triton.jit
def _fold_ovf_merge_kernel(
    SortedKeyWave: tl.tensor,
    KeyStarts: tl.tensor,
    PartialOut: tl.tensor,
    OvfAcc: tl.tensor,
    SEG_SPLIT: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    uk = tl.program_id(0)
    st = tl.load(KeyStarts + uk)
    key = (tl.load(SortedKeyWave + st) >> 16).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.load(OvfAcc + key * D + offs, mask=mask, other=0.0)
    for seg in tl.static_range(SEG_SPLIT):
        acc = acc + tl.load(
            PartialOut + (uk.to(tl.int64) * SEG_SPLIT + seg) * D + offs,
            mask=mask,
            other=0.0,
        )
    tl.store(OvfAcc + key * D + offs, acc, mask=mask)


@triton.jit
def _fold_sorted_ovf_kernel(
    SortedKeyWave: tl.tensor,
    Perm: tl.tensor,
    EvMeta: tl.tensor,
    OvfBuf: tl.tensor,
    OvfAcc: tl.tensor,
    KeyStarts: tl.tensor,
    KeyEnds: tl.tensor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    uk = tl.program_id(0)
    st = tl.load(KeyStarts + uk)
    ed = tl.load(KeyEnds + uk)
    key = (tl.load(SortedKeyWave + st) >> 16).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.load(OvfAcc + key * D + offs, mask=mask, other=0.0)
    for ei in range(st, ed):
        orig_idx = tl.load(Perm + ei).to(tl.int64)
        rec0 = tl.load(EvMeta + orig_idx * 2 + 0).to(tl.int64)
        ecnt = tl.load(EvMeta + orig_idx * 2 + 1)
        for ri in range(0, ecnt):
            acc = acc + tl.load(OvfBuf + (rec0 + ri) * D + offs, mask=mask, other=0.0)
    tl.store(OvfAcc + key * D + offs, acc, mask=mask)


@triton.jit
def _final_fold_planes_kernel(
    Planes: tl.tensor,
    OvfAcc: tl.tensor,
    FirstWave: tl.tensor,
    dKV_out: tl.tensor,
    Skv: int,
    NUM_PLANES: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    k = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.load(OvfAcc + k.to(tl.int64) * D + offs, mask=mask, other=0.0)
    p_stride = tl.cast(NUM_PLANES, tl.int64) * Skv
    for p in tl.static_range(NUM_PLANES):
        row = tl.cast(p, tl.int64) * Skv + k
        if tl.load(FirstWave + row) < 0x7FFFFFFF:
            acc = acc + tl.load(Planes + row * D + offs, mask=mask, other=0.0)
    for p in tl.static_range(NUM_PLANES):
        row = p_stride + tl.cast(p, tl.int64) * Skv + k
        if tl.load(FirstWave + row) < 0x7FFFFFFF:
            acc = acc + tl.load(Planes + row * D + offs, mask=mask, other=0.0)
    # Match cuDNN's 16x256b FP32 accumulator column layout (512 main + 64 tail for D=576).
    i64 = offs // 64
    rem64 = offs % 64
    j32 = rem64 // 32
    t32 = rem64 % 32
    out_main = (t32 // 4) + (t32 % 4) * 8 + j32 * 32 + i64 * 64
    kt = (t32 // 2) + j32 * 16
    out_tail = 512 + (kt // 8) * 16 + (kt % 8) + (t32 % 2) * 8
    out_col = tl.where(offs < 512, out_main, out_tail)
    tl.store(dKV_out + k.to(tl.int64) * D + out_col, acc.to(tl.bfloat16), mask=mask)


_CUTE_TYPES = {
    torch.bfloat16: c.BFloat16,
    torch.float32: c.Float32,
    torch.int32: c.Int32,
    torch.uint32: c.Uint32,
    torch.int64: c.Int64,
}


@lru_cache(maxsize=4)
def _preplanned_kernel_classes() -> tuple[type[Any], type[Any]]:
    # Lazy GPU-only cuDNN imports so CPU-only test imports stay clean.
    from cudnn.deepseek_sparse_attention.sparse_attention_backward import (
        dsa_bwd_sm100 as dsa_mod,
    )
    from cudnn.deepseek_sparse_attention.sparse_attention_backward.dsa_bwd_sm100_deterministic import (
        FlashAttentionDSABackwardSm100DeterministicRankShard,
    )

    class _Base(FlashAttentionDSABackwardSm100DeterministicRankShard):
        rank_bits_in_main = False
        finalize_dkv = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.rank_strided = True

        @cute.jit
        def make_dKV_accumulator(
            self, workspace_dKV: cute.Tensor, total_seqlen_KV: Int32, head_dim: Int32
        ) -> cute.Tensor:
            ptr = cute.recast_ptr(workspace_dKV.iterator, dtype=self.acc_dtype)
            return cute.make_tensor(
                ptr,
                cute.make_layout(
                    (head_dim, Int32(0x3FFFFFFF), (1, 1)),
                    stride=(1, Int64(head_dim), (0, 0)),
                ),
            )

        @cute.jit
        def select_dKV_accumulator(
            self, mdKV_acc: cute.Tensor, max_seqlen_kv: Int32, token_idx: Int32
        ) -> cute.Tensor:
            return mdKV_acc

        @cute.jit
        def initialize_dKV_workspace(
            self, mdKV_acc: cute.Tensor, problem_shape: Any, stream: cuda.CUstream
        ) -> None:
            pass

        @cute.jit
        def prepare_dKV_relay(
            self,
            mdKV_acc: Any,
            mTopkIdxs: Any,
            mTopkLength: Any,
            problem_shape: Any,
            stream: Any,
        ) -> None:
            pass

        @cute.jit
        def prepare_dKV_wave(
            self,
            mdKV_acc: Any,
            mTopkIdxs: Any,
            mTopkLength: Any,
            problem_shape: Any,
            q_offset: Any,
            stream: Any,
        ) -> None:
            pass

        @cute.jit
        def finish_dKV_waves(
            self,
            mdKV_acc: Any,
            mTopkIdxs: Any,
            mTopkLength: Any,
            problem_shape: Any,
            stream: Any,
        ) -> None:
            pass

        @cute.jit
        def rank_query_tables(
            self,
            mdKV_acc: cute.Tensor,
            max_seqlen_kv: Int32,
            token_idx: Int32,
            total_q: Int32,
        ) -> tuple[cute.Pointer, cute.Pointer, Int32]:
            words = cute.recast_ptr(mdKV_acc.iterator, dtype=Int32)
            query_codes = words + Int64(token_idx) * Int64(self.max_topk)
            return query_codes, words, Int32(0)

        @cute.jit
        def _prefetch_record_offsets(
            self,
            row_offsets: Any,
            max_seqlen_kv: Any,
            rNextIdx: Any,
            rNextCode: Any,
            rNextFirst: Any,
        ) -> None:
            for i in cutlass.range_constexpr(8):
                rNextFirst[i] = Int32(0)

    class _PDL(_Base):
        pass

    class _Sync(_Base):
        pass

    # CuTeDSL requires real source on disk to transform a patched __call__.
    # Patch __call__ to accept a wave window [w_begin, w_end) so all waves share
    # one full-stride plan while reusing a small bounded overflow buffer per window.
    call_src = textwrap.dedent(
        inspect.getsource(dsa_mod.FlashAttentionDSABackwardSm100.__call__)
    )
    sig_anchor = "    stream: cuda.CUstream,\n"
    loop_anchor = "    for q_offset in cutlass.range(0, problem_shape[0], q_wave_size, unroll=1):\n"
    sum_anchor = (
        "    if cutlass.const_expr(self.run_sum_odo and not self.rank_chain):\n"
    )
    dsink_anchor = (
        "    if cutlass.const_expr(self.run_dsink):\n"
        "        self.finalize_dSink(sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape, stream)"
    )
    if (
        "use_pdl=self.rank_shard" not in call_src
        or sig_anchor not in call_src
        or loop_anchor not in call_src
        or sum_anchor not in call_src
        or dsink_anchor not in call_src
    ):
        raise RuntimeError(
            "Unexpected cuDNN FlashAttentionDSABackwardSm100.__call__ signature"
        )
    windowed_src = (
        call_src.replace(
            sig_anchor,
            sig_anchor + "    w_begin: Int32,\n    w_end: Int32,\n",
            1,
        )
        .replace(
            loop_anchor,
            "    for q_offset in cutlass.range(w_begin * q_wave_size, w_end * q_wave_size, q_wave_size, unroll=1):\n",
            1,
        )
        .replace(
            sum_anchor,
            sum_anchor + "        if w_begin == Int32(0):\n",
            1,
        )
        .replace(
            "        sum_OdO_grid = self._compute_sum_OdO_grid(problem_shape, self.sum_OdO_block_q)\n",
            "            sum_OdO_grid = self._compute_sum_OdO_grid(problem_shape, self.sum_OdO_block_q)\n",
            1,
        )
        .replace(
            "        self.sum_OdO(\n",
            "            self.sum_OdO(\n",
            1,
        )
        .replace(
            dsink_anchor,
            "    if cutlass.const_expr(self.run_dsink):\n"
            "        if w_begin == Int32(0):\n"
            "            self.finalize_dSink(sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape, stream)",
            1,
        )
    )
    # Indent the remaining lines of the sum_OdO launch block inside `if w_begin == Int32(0):`.
    out_lines: list[str] = []
    in_sum_block = False
    for line in windowed_src.splitlines():
        if line == "            self.sum_OdO(":
            in_sum_block = True
            out_lines.append(line)
            continue
        if in_sum_block:
            if line == "        )":
                out_lines.append("            )")
                in_sum_block = False
                continue
            out_lines.append("    " + line if line else line)
            continue
        out_lines.append(line)
    pdl_src = "\n".join(out_lines) + "\n"
    if not pdl_src.lstrip().startswith("@cute.jit"):
        pdl_src = "@cute.jit\n" + pdl_src
    sync_src = pdl_src.replace("use_pdl=self.rank_shard", "use_pdl=False")

    header = "from cudnn.deepseek_sparse_attention.sparse_attention_backward.dsa_bwd_sm100 import *\n"

    def _load_call(name: str, body: str) -> Any:
        mod_path = Path(tempfile.gettempdir()) / f"{name}_{os.getpid()}.py"
        mod_path.write_text(header + body)
        spec = importlib.util.spec_from_file_location(name, mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.__call__

    _PDL.__call__ = _load_call("loom_preplanned_bwd_pdl_call", pdl_src)
    _Sync.__call__ = _load_call("loom_preplanned_bwd_sync_call", sync_src)
    return _Sync, _PDL


@lru_cache(maxsize=8)
def _compiled_plan(num_planes: int, gpu_arch: str) -> Any:
    i32 = make_ptr(c.Int32, 0, c.AddressSpace.gmem, assumed_align=16)
    u32 = make_ptr(c.Uint32, 0, c.AddressSpace.gmem, assumed_align=16)
    i64 = make_ptr(c.Int64, 0, c.AddressSpace.gmem, assumed_align=16)
    p_ptrs = (i32, u32, i32, i32, i32, i32, i64, i32, i32, i64)
    return cute.compile(
        _launch_plan_sm100,
        p_ptrs,
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        num_planes,
        cuda.CUstream(0),
        options=f"--gpu-arch {gpu_arch} --opt-level 3",
    )


@lru_cache(maxsize=16)
def _compiled_bwd(
    head_dim: int,
    head_dim_v: int,
    num_heads: int,
    max_topk: int,
    use_pdl: bool,
    gpu_arch: str,
) -> Any:
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._interface_sm100 import (
        torch2cute_dtype_map,
    )
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._rank_common_sm100 import (
        RANK_M64_WAVE,
    )
    from cudnn.deepseek_sparse_attention.utils.compiler import compile_options

    element_dtype = torch2cute_dtype_map[torch.bfloat16]
    total_s_q = cute.sym_int()
    total_s_kv = cute.sym_int()

    def _mk(dt: Any, sh: tuple[Any, ...]) -> Any:
        return cute.runtime.make_fake_compact_tensor(
            dt, sh, stride_order=tuple(range(len(sh) - 1, -1, -1)), assumed_align=16
        )

    q = _mk(element_dtype, (total_s_q, num_heads, head_dim))
    kv = _mk(element_dtype, (total_s_kv, head_dim))
    out = _mk(element_dtype, (total_s_q, num_heads, head_dim_v))
    lse = _mk(cutlass.Float32, (total_s_q, num_heads))
    sink = _mk(cutlass.Float32, (num_heads,))
    indices = _mk(cutlass.Int32, (total_s_q, max_topk))
    ws_lse = _mk(cutlass.Uint8, (1, num_heads, cute.sym_int(), 8))
    ws_dkv = _mk(cutlass.Uint8, (1, 1, cute.sym_int(), head_dim * 4))
    problem_shape = (
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(head_dim),
        (cutlass.Int32(num_heads), cutlass.Int32(1)),
    )
    sync_cls, pdl_cls = _preplanned_kernel_classes()
    k_cls = pdl_cls if use_pdl else sync_cls
    kernel = k_cls(
        element_dtype=element_dtype,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        block_tile=64,
        max_topk=max_topk,
        num_heads=num_heads,
        rank_wave=RANK_M64_WAVE,
        rank_mode=0,
    )
    return cute.compile(
        kernel,
        problem_shape,
        q,
        kv,
        out,
        out,
        lse,
        sink,
        indices,
        None,
        q,
        kv,
        sink,
        ws_lse,
        ws_dkv,
        cutlass.Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        cutlass.Int32(0),
        cutlass.Int32(1),
        options=compile_options(gpu_arch=gpu_arch),
    )


def _fold_overflow(
    ev_key_wave: Tensor,
    ev_meta: Tensor,
    ovf_buf_view: Tensor,
    ovf_acc: Tensor,
    n_evs: int,
    n_recs: int,
    d: int,
    bd: int,
) -> None:
    if n_evs <= 0:
        return
    device = ovf_acc.device
    kw_slice = ev_key_wave[:n_evs]
    sorted_kw, perm = torch.sort(kw_slice)
    keys_sorted = sorted_kw >> 16
    diff = torch.ones((n_evs,), device=device, dtype=torch.bool)
    if n_evs > 1:
        diff[1:] = keys_sorted[1:] != keys_sorted[:-1]
    starts = torch.nonzero(diff, as_tuple=False).squeeze(-1).to(torch.int32)
    ends = torch.empty_like(starts)
    if starts.numel() > 1:
        ends[:-1] = starts[1:]
    ends[-1] = n_evs
    n_uk = starts.numel()
    if n_uk < 8192 and n_recs > 500_000:
        seg_split = 16
        partials = torch.empty((n_uk, seg_split, d), device=device, dtype=torch.float32)
        _fold_ovf_seg_kernel[(n_uk, seg_split)](
            sorted_kw,
            perm.to(torch.int32),
            ev_meta,
            ovf_buf_view,
            partials,
            starts,
            ends,
            SEG_SPLIT=seg_split,
            D=d,
            BLOCK_D=bd,
        )
        _fold_ovf_merge_kernel[(n_uk,)](
            sorted_kw,
            starts,
            partials,
            ovf_acc,
            SEG_SPLIT=seg_split,
            D=d,
            BLOCK_D=bd,
        )
    else:
        _fold_sorted_ovf_kernel[(n_uk,)](
            sorted_kw,
            perm.to(torch.int32),
            ev_meta,
            ovf_buf_view,
            ovf_acc,
            starts,
            ends,
            D=d,
            BLOCK_D=bd,
        )


def preplanned_sparse_attention_backward_sm100(
    q: Tensor,
    kv: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    sinks: Tensor,
    indices: Tensor,
    scale: float,
    *,
    num_planes: int = _DEFAULT_PLANES,
    exec_chunk_waves: int = _DEFAULT_EXEC_CHUNK_WAVES,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic SM100/SM103 Sparse MLA backward with decoupled strided pre-planning."""
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._interface_sm100 import (
        _sm100_gpu_arch_flag,
    )
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._rank_common_sm100 import (
        RANK_M64_WAVE,
    )
    from cudnn.deepseek_sparse_attention.utils.tensor_conversion import to_cute_tensor

    tq, h, d = q.shape
    d_v = out.shape[2]
    skv = kv.shape[0]
    topk = indices.shape[1]
    device = q.device
    cap = torch.cuda.get_device_capability(device)
    gpu_arch = _sm100_gpu_arch_flag(cap)
    wave_ctas = RANK_M64_WAVE
    total_waves = (tq + wave_ctas - 1) // wave_ctas
    exec_cw = min(total_waves, exec_chunk_waves)
    n_chunks = (total_waves + exec_cw - 1) // exec_cw
    total_plane_rows = 2 * num_planes * skv
    code_rows = (tq * topk + d - 1) // d
    n_sms = torch.cuda.get_device_properties(device).multi_processor_count
    n_plan_slots = min(n_sms, total_waves)

    ev_cap_chunk = max(
        65536,
        (exec_cw * wave_ctas * topk) // (num_planes + 1) + exec_cw * wave_ctas,
    )

    p_k = _compiled_plan(num_planes, gpu_arch)
    cu_stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    bd = next_power_of_2(d)

    # Plan all strided waves in one all-SM launch using small temporary scratch.
    dest_code_tmp = torch.empty((tq * topk,), device=device, dtype=torch.int32)
    first_wave = torch.full(
        (2, num_planes, skv), 0x7FFFFFFF, device=device, dtype=torch.int32
    )
    row_bits = torch.zeros((n_plan_slots, skv, 8), device=device, dtype=torch.uint32)
    touched_keys = torch.empty((n_plan_slots, skv), device=device, dtype=torch.int32)
    touched_cnt = torch.zeros((n_plan_slots,), device=device, dtype=torch.int32)
    ovf_base = torch.empty((n_plan_slots, skv), device=device, dtype=torch.int32)
    ev_key_wave = torch.empty(
        (n_chunks, ev_cap_chunk), device=device, dtype=torch.int64
    )
    ev_meta = torch.empty((n_chunks, ev_cap_chunk, 2), device=device, dtype=torch.int32)
    chunk_alloc_i64 = torch.zeros((n_chunks,), device=device, dtype=torch.int64)

    p_tensors = (
        indices,
        row_bits,
        touched_keys,
        touched_cnt,
        ovf_base,
        dest_code_tmp,
        ev_key_wave,
        ev_meta,
        first_wave,
        chunk_alloc_i64,
    )
    p_ptrs = tuple(
        make_ptr(
            _CUTE_TYPES[t.dtype],
            t.data_ptr(),
            c.AddressSpace.gmem,
            assumed_align=16,
        )
        for t in p_tensors
    )
    p_k(
        p_ptrs,
        c.Int32(tq),
        c.Int32(skv),
        c.Int32(topk),
        c.Int32(total_waves),
        c.Int32(exec_cw),
        c.Int32(ev_cap_chunk),
        c.Int32(wave_ctas),
        c.Int32(n_plan_slots),
        c.Int32(code_rows),
        cu_stream,
    )
    packed_list = [int(v) for v in chunk_alloc_i64.tolist()]
    c_recs = [v & 0xFFFFFFFF for v in packed_list]
    c_evs = [(v >> 32) & 0xFFFFFFFF for v in packed_list]
    max_chunk_recs = max(c_recs) if c_recs else 0
    if max(c_evs, default=0) > ev_cap_chunk:
        raise RuntimeError(
            f"Chunk overflow events ({max(c_evs)}) exceeded ev_cap_chunk ({ev_cap_chunk})"
        )

    # Free planning scratch before allocating the exact-sized dKV workspace.
    del row_bits, touched_keys, touched_cnt, ovf_base, chunk_alloc_i64

    total_ws_rows = code_rows + total_plane_rows + max_chunk_recs
    ws_dkv_u8 = torch.empty(
        (1, 1, total_ws_rows, d * 4), device=device, dtype=torch.uint8
    )
    ws_dkv_f32 = ws_dkv_u8.view(torch.float32).view(total_ws_rows, d)
    dest_code_dst = ws_dkv_u8.view(torch.int32).view(-1)[: tq * topk]
    planes_view = ws_dkv_f32[code_rows : code_rows + total_plane_rows]
    ovf_buf_view = ws_dkv_f32[
        code_rows + total_plane_rows : code_rows + total_plane_rows + max_chunk_recs
    ]
    _tag_fresh_kernel[(triton.cdiv(tq * topk, 1024),)](
        dest_code_tmp,
        dest_code_dst,
        first_wave,
        tq,
        0,
        total_waves,
        topk,
        code_rows,
        total_plane_rows,
        BLOCK=1024,
    )
    del dest_code_tmp

    ws_lse_rows = ((tq + 255) // 256) * 256
    ws_lse_u8 = torch.empty((1, h, ws_lse_rows, 8), device=device, dtype=torch.uint8)
    dq = torch.empty_like(q)
    dkv = torch.empty_like(kv)
    d_sink = torch.empty_like(sinks)
    ovf_acc = torch.zeros((skv, d), device=device, dtype=torch.float32)

    use_pdl = tq >= 4 * wave_ctas
    bwd_k = _compiled_bwd(d, d_v, h, topk, use_pdl, gpu_arch)
    problem_shape = (
        cutlass.Int32(tq),
        cutlass.Int32(skv),
        cutlass.Int32(d),
        (cutlass.Int32(h), cutlass.Int32(1)),
    )
    q_t = to_cute_tensor(q)
    kv_t = to_cute_tensor(kv)
    out_t = to_cute_tensor(out)
    dout_t = to_cute_tensor(dout)
    lse_t = to_cute_tensor(lse)
    sinks_t = to_cute_tensor(sinks)
    idx_t = to_cute_tensor(indices)
    dq_t = to_cute_tensor(dq)
    dkv_t = to_cute_tensor(dkv)
    dsink_t = to_cute_tensor(d_sink)
    ws_lse_t = to_cute_tensor(ws_lse_u8)
    ws_dkv_t = to_cute_tensor(ws_dkv_u8)

    for c_idx in range(n_chunks):
        w0 = c_idx * exec_cw
        w1 = min(total_waves, w0 + exec_cw)
        bwd_k(
            problem_shape,
            q_t,
            kv_t,
            out_t,
            dout_t,
            lse_t,
            sinks_t,
            idx_t,
            None,
            dq_t,
            dkv_t,
            dsink_t,
            ws_lse_t,
            ws_dkv_t,
            cutlass.Float32(scale),
            cu_stream,
            cutlass.Int32(w0),
            cutlass.Int32(w1),
        )
        _fold_overflow(
            ev_key_wave[c_idx],
            ev_meta[c_idx],
            ovf_buf_view,
            ovf_acc,
            c_evs[c_idx],
            c_recs[c_idx],
            d,
            bd,
        )

    del ws_lse_u8, ev_key_wave, ev_meta

    _final_fold_planes_kernel[(skv,)](
        planes_view,
        ovf_acc,
        first_wave,
        dkv,
        skv,
        NUM_PLANES=num_planes,
        D=d,
        BLOCK_D=bd,
    )
    return dq, dkv, d_sink
