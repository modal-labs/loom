"""Shared CuTeDSL primitives and cached launchers for block-scaled casts."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from torch import Tensor


@dsl_user_op
def _ptx[Reg: (Float32, Int32)](
    result: type[Reg],
    code: str,
    constraints: str,
    *args: Float32 | Int32,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Reg:
    """Pure register math. Allow the compiler to combine repeated conversions."""
    return result(
        llvm.inline_asm(
            T.f32() if result is Float32 else T.i32(),
            [v.ir_value(loc=loc, ip=ip) for v in args],
            code,
            constraints,
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def packed_op(code: str, *args: Int32) -> Int32:
    return _ptx(Int32, code, "=r" + ",r" * len(args), *args)


def approx_tanh(x: Float32) -> Float32:
    return _ptx(Float32, "tanh.approx.f32 $0,$1;", "=f,f", x)


def divide(x: Float32, y: Float32) -> Float32:
    return _ptx(Float32, "div.rn.f32 $0,$1,$2;", "=f,f,f", x, y)


def subrn(x: Float32, y: Float32) -> Float32:
    return _ptx(Float32, "sub.rn.f32 $0,$1,$2;", "=f,f,f", x, y)


def encode_pair(x: Float32, y: Float32) -> Int32:
    return _ptx(
        Int32,
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b,$2,$1; cvt.u32.u8 $0,b; }",
        "=r,f,f",
        x,
        y,
    )


def decode_pair(q: Int32, high: bool) -> Float32:
    target = "h1" if high else "h0"
    return _ptx(
        Float32,
        "{ .reg .b8 b; .reg .b32 d; .reg .b16 h0,h1; cvt.u8.u32 b,$1;"
        " cvt.rn.f16x2.e2m1x2 d,b; mov.b32 {h0,h1},d; cvt.f32.f16 $0," + target + "; }",
        "=f,r",
        q,
    )


@cute.jit
def view(p: cute.Pointer, offset: Int64, n: c.Constexpr) -> cute.Tensor:
    return cute.make_tensor(p + offset, cute.make_layout(n))


@cute.jit
def loadvec(p: cute.Pointer, offset: Int64, n: c.Constexpr) -> cute.Tensor:
    frag = cute.make_rmem_tensor(n, p.dtype)
    cute.autovec_copy(view(p, offset, n), frag)
    return frag


@cute.jit
def sf_offset(pm: Int64, group: Int32, groups: c.Constexpr) -> Int64:
    # Physical CUTLASS scale tile [32, 4, 4], including the last partial K tile.
    return (
        (pm // 128 * cute.ceil_div(groups, 4) + group // 4) * 512
        + pm % 32 * 16
        + pm % 128 // 32 * 4
        + group % 4
    )


def packed_max(a: Int32, b: Int32) -> Int32:
    return packed_op("max.xorsign.abs.bf16x2 $0,$1,$2;", a, b)


def quant4(a: Int32, b: Int32, inv: Int32, inv_b: Int32 | None = None) -> Int32:
    return packed_op(
        "{ .reg .b32 a,b; .reg .b16 lo,hi; mul.rn.bf16x2 a,$1,$3; mul.rn.bf16x2 b,$2,$4;"
        " cvt.rn.satfinite.e4m3x2.bf16x2 lo,a; cvt.rn.satfinite.e4m3x2.bf16x2 hi,b; mov.b32 $0,{lo,hi}; }",
        a,
        b,
        inv,
        inv if inv_b is None else inv_b,
    )


@cute.jit
def reduce_max(x: Float32, lane: Int32, lanes: c.Constexpr) -> Float32:
    for bit in c.range_constexpr(min(5, lanes.bit_length() - 1)):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=1 << bit))
    if c.const_expr(lanes > 32):
        smem = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(lanes // 32), byte_alignment=4
        )
        if lane % 32 == 0:
            smem[lane // 32] = x
        cute.arch.sync_threads()
        x = smem[0]
        for i in c.range_constexpr(1, lanes // 32):
            x = cute.arch.fmax(x, smem[i])
    return x


_DTYPES = {
    torch.bfloat16: c.BFloat16,
    torch.float16: c.Float16,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.uint64: c.Uint64,
    torch.uint8: c.Uint8,
    torch.float8_e4m3fn: c.Float8E4M3FN,
    torch.float32: Float32,
}


@lru_cache(maxsize=256)
def _compile(
    launcher: Callable,
    device: torch.device,
    signature: tuple[tuple[type[c.Numeric], int], ...],
    config: tuple,
) -> Callable:
    # Compile with placeholder addresses. Both row count and stream are runtime
    # arguments so changing routes or streams can reuse the same device code.
    with torch.cuda.device(device):
        pointers = tuple(
            make_ptr(dtype, 0, c.AddressSpace.gmem, assumed_align=align)
            if align
            else Int64(0)
            for dtype, align in signature
        )
        return cute.compile(launcher, pointers, Int32(1), config, cuda.CUstream(0))


def dispatch(
    launcher: Callable,
    x: Tensor,
    buffers: tuple[Tensor | int | None, ...],
    config: tuple,
) -> None:
    if not x.size(0):
        return
    signature = []
    pointers = []
    for tensor in buffers:
        if isinstance(tensor, int):
            # Stream IDs are runtime scalars so all layers share one compiled kernel.
            signature.append((Int64, 0))
            pointers.append(Int64(tensor))
            continue
        if tensor is None:
            dtype, address, alignment = c.Uint8, 0, 1
        else:
            if tensor.device != x.device or not tensor.is_contiguous():
                raise ValueError("Cast buffers must be contiguous on the same device")
            dtype = _DTYPES[tensor.dtype]
            address = tensor.data_ptr()
            alignment = (
                min(16, address & -address) if address else tensor.element_size()
            )
        signature.append((dtype, alignment))
        pointers.append(
            make_ptr(dtype, address, c.AddressSpace.gmem, assumed_align=alignment)
        )
    with torch.cuda.device(x.device):
        kernel = _compile(launcher, x.device, tuple(signature), config)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        kernel(tuple(pointers), Int32(x.size(0)), stream)
