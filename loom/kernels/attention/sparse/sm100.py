"""Blackwell synchronization and indexed tensor copies for sparse attention."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
from cutlass import Int32
from cutlass._mlir import ir
from cutlass._mlir.dialects import cute_nvgpu, llvm
from cutlass.cutlass_dsl import dsl_user_op


def kv_widths(query: int) -> tuple[int, int]:
    """Return the packed KV row width and the output width per head."""
    if query == 256:
        return 2 * query, query
    if query in (512, 576):
        return query, 512
    raise ValueError("Expected 256, 512 or 576 query channels")


@dsl_user_op
def before_sync(
    *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> None:
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::before_thread_sync;",
        "",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def gather(
    atom: cute.CopyAtom,
    dst: cute.Pointer,
    ready: cute.Pointer,
    keys: cute.Tensor,
    start: c.Constexpr,
    panels: c.Constexpr,
    stride: c.Constexpr,
    col: c.Constexpr = 0,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Gather four rows in 128-byte panels, with a shared-memory stride in elements."""
    ptr_ty = ir.Type.parse(
        "!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>"
    )
    tma = atom._unpack(tma_bar_ptr=ready, loc=loc, ip=ip)
    ptr = cute_nvgpu.get_tma_desc_addr(ptr_ty, tma, loc=loc, ip=ip)
    rows = [keys[start + i] for i in range(4)]
    for i in range(panels):
        args = [
            (dst + stride * i).toint(),
            ptr.toint(),
            ready.toint(),
            Int32(col + i * 64),
            *rows,
        ]
        llvm.inline_asm(
            None,
            [v.ir_value() for v in args],
            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1 "
            "[$0], [$1, {$3,$4,$5,$6,$7}], [$2];",
            "r,l,r,r,r,r,r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def load_tile(
    atom: cute.CopyAtom,
    dst: cute.Pointer,
    ready: cute.Pointer,
    row: Int32,
    col: Int32,
    batch: Int32 | None = None,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    ptr_ty = ir.Type.parse(
        "!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>"
    )
    tma = atom._unpack(tma_bar_ptr=ready, loc=loc, ip=ip)
    ptr = cute_nvgpu.get_tma_desc_addr(ptr_ty, tma, loc=loc, ip=ip)
    args = [dst.toint(), ptr.toint(), ready.toint(), col, row]
    if batch is not None:
        args.append(batch)
    rank, coords, constraints = (
        ("2d", "{$3,$4}", "r,l,r,r,r")
        if batch is None
        else ("3d", "{$3,$4,$5}", "r,l,r,r,r,r")
    )
    llvm.inline_asm(
        None,
        [v.ir_value() for v in args],
        f"cp.async.bulk.tensor.{rank}.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::1 "
        f"[$0], [$1, {coords}], [$2];",
        constraints,
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_tile(
    atom: cute.CopyAtom,
    src: cute.Pointer,
    row: Int32,
    col: Int32,
    batch: Int32 | None = None,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    ty = ir.Type.parse(
        "!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>"
    )
    ptr = cute_nvgpu.get_tma_desc_addr(ty, atom._unpack(loc=loc, ip=ip), loc=loc, ip=ip)
    args = [ptr.toint(), src.toint(), col, row]
    if batch is not None:
        args.append(batch)
    rank, coords, constraints = (
        ("2d", "{$2,$3}", "l,r,r,r")
        if batch is None
        else ("3d", "{$2,$3,$4}", "l,r,r,r,r")
    )
    llvm.inline_asm(
        None,
        [v.ir_value() for v in args],
        f"cp.async.bulk.tensor.{rank}.global.shared::cta.bulk_group [$0, {coords}], [$1];",
        constraints,
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
