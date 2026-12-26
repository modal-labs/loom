"""CuTe DSL operations shared by the Blackwell indexed attention kernels."""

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
from flash_attn.cute.mma_sm100_desc import Major, make_instr_desc
from torch import Tensor


@cute.jit
def view(p: cute.Pointer, offset: Int64, n: c.Constexpr) -> cute.Tensor:
    return cute.make_tensor(p + offset, cute.make_layout(n))


@dsl_user_op
def copy_16b(
    dst: cute.Pointer,
    src: cute.Pointer,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    llvm.inline_asm(
        None,
        [dst.toint().ir_value(), src.toint().ir_value()],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def load_row(src: cute.Pointer, dst: cute.Pointer, row: Int32, lane: Int32) -> None:
    for i in c.range_constexpr(4):
        d = i * 64 + lane * 8
        copy_16b(dst + swizzle(row, d), src + d)


@dsl_user_op
def store_page(
    dst: cute.Pointer,
    values: cute.Tensor,
    selected: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Stream four BF16 score gradients and four probabilities for one head."""
    llvm.inline_asm(
        None,
        [dst.toint().ir_value()]
        + [values[i].ir_value() for i in range(4)]
        + [selected.ir_value()],
        "{ .reg .pred p; setp.ne.s32 p, $5, 0; "
        "@p st.global.cs.v4.u32 [$0], {$1,$2,$3,$4}; }",
        "l,r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mma(
    dst: Int32,
    a: Int32,
    b: Int32,
    add: Int32,
    op: c.Constexpr,
    *,
    steps: c.Constexpr = 4,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Issue a BF16 MMA tile with FP32 accumulation.

    score: Q K.T or dO V.T from shared, 128 x 64 x 256.
    dq: dS K or P V from tensor and shared memory, 128 x 256 x (16 * steps).
    dkv: Q.T dS or dO.T P from shared, 128 x 64 x 64.
    """
    assert op in ("score", "dq", "dkv")
    instr = make_instr_desc(
        c.BFloat16,
        c.BFloat16,
        Float32,
        128,
        256 if op == "dq" else 64,
        Major.MN if op == "dkv" else Major.K,
        Major.K if op == "score" else Major.MN,
    )

    # Addresses and strides in units of 16 bytes. Each SW128 panel holds
    # eight rows of 256 channels (Q/K/V/dO) or 64 channels (dS/P).
    def desc(stride: int, leading: int) -> int:
        return 2 << 61 | 1 << 46 | stride << 32 | leading << 16

    ad = desc(256, 64 if op == "dkv" else 1)
    bd = desc(64, 8) if op == "dkv" else desc(256, 64 if op == "dq" else 1)
    ops = [
        "{ .reg .b64 a,b; .reg .b32 i; .reg .pred p;",
        f"mov.b32 i,{instr}; setp.ne.b32 p,$3,0;",
    ]
    for step in range(16 if op == "score" else steps):
        # In K-major order, advance 16 channels per MMA. Transposed
        # operands instead advance two eight-row panels.
        off = step // 4 * 64 + step % 4 * 2
        sa = off if op == "score" else step * 512
        sb = off if op == "score" else step * (512 if op == "dq" else 128)
        src = f"[$1+{step * 8}]"
        if op != "dq":
            ops.append(f"cvt.u64.u32 a,$1; add.u64 a,a,{hex(ad + sa)};")
            src = "a"
        ops.append(f"cvt.u64.u32 b,$2; add.u64 b,b,{hex(bd + sb)};")
        pred = "1" if step else "p"
        ops.append(f"tcgen05.mma.cta_group::1.kind::f16 [$0],{src},b,i,{pred};")
    ops.append("}")
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (dst, a, b, add)],
        "\n".join(ops),
        "r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tload(
    ptr: Int32,
    n: c.Constexpr,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> tuple:
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["f32"] * n) + ")>")
    vals = ",".join("$" + str(i) for i in range(n))
    res = llvm.inline_asm(
        ty,
        [ptr.ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{vals}}}, [${n}];",
        "=f," * n + "r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(n)
    )


@cute.jit
def swizzle(t: Int32, d: Int32) -> Int32:
    return t // 8 * 2048 + d // 64 * 512 + t % 8 * 64 + ((d % 64) ^ ((t % 8) * 8))


@dsl_user_op
def tstore(
    dst: Int32,
    frag: cute.Tensor,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    regs = ",".join(f"${i + 1}" for i in range(32))
    llvm.inline_asm(
        None,
        [dst.ir_value()] + [frag[i].ir_value() for i in range(32)],
        f"tcgen05.st.sync.aligned.32x32b.x32.b32 [$0], {{{regs}}};",
        "r" + ",r" * 32,
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


_TYPES = {torch.bfloat16: c.BFloat16, torch.float32: c.Float32, torch.int32: c.Int32}


@lru_cache(maxsize=32)
def _compile(
    fn: Callable,
    device: torch.device,
    types: tuple[torch.dtype, ...],
    ndim: int,
    config: tuple[int, ...],
) -> Callable:
    pointers = tuple(
        make_ptr(_TYPES[dtype], 0, c.AddressSpace.gmem, assumed_align=16)
        for dtype in types
    )
    return cute.compile(fn, pointers, *([c.Int32(1)] * ndim), *config, cuda.CUstream(0))


def launch(
    fn: Callable, tensors: tuple[Tensor, ...], sizes: tuple[int, ...], *config: int
) -> None:
    device = tensors[0].device
    ptrs = []
    for t in tensors:
        ptr = t.data_ptr()
        if t.device != device or not t.is_contiguous() or ptr % 16:
            raise ValueError("Expected contiguous, 16-byte aligned buffers on one GPU")
        ptrs.append(
            make_ptr(_TYPES[t.dtype], ptr, c.AddressSpace.gmem, assumed_align=16)
        )
    with torch.cuda.device(device):
        kernel = _compile(
            fn, device, tuple(t.dtype for t in tensors), len(sizes), config
        )
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        kernel(tuple(ptrs), *(c.Int32(n) for n in sizes), stream)
