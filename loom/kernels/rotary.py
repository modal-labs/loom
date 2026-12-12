"""Vectorized split-half BF16 rotary transform and its transpose."""

from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from torch import Tensor
from torch.autograd.function import FunctionCtx

from .blockscaled_cast import _dispatch, loadvec, view


@dsl_user_op
def _component(
    a: Int32,
    b: Int32,
    cos: Int32,
    sin: Int32,
    subtract: bool,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    # HF rounds both products before addition. An FMA can change top-k routes.
    op = "sub" if subtract else "add"
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip) for x in (a, b, cos, sin)],
            "{ .reg .b32 x,y; mul.rn.bf16x2 x,$1,$3; mul.rn.bf16x2 y,$2,$4; "
            + op
            + ".rn.bf16x2 $0,x,y; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _rotate(
    src: cute.Pointer,
    dst: cute.Pointer,
    base: Int64,
    cos: cute.Tensor,
    sin: cute.Tensor,
    backward: c.Constexpr,
) -> None:
    left = loadvec(src, base, 8)
    right = loadvec(src, base + 32, 8)
    a, b = cute.recast_tensor(left, Int32), cute.recast_tensor(right, Int32)
    for j in c.range_constexpr(4):
        x, y = a[j], b[j]
        a[j] = _component(x, y, cos[j], sin[j], not backward)
        b[j] = _component(y, x, cos[j], sin[j], backward)
    cute.autovec_copy(left, view(dst, base, 8))
    cute.autovec_copy(right, view(dst, base + 32, 8))


@cute.kernel
def _rope_qk(
    buffers: tuple, qh: c.Constexpr, kh: c.Constexpr, backward: c.Constexpr
) -> None:
    q, k, cos, sin, oq, ok = buffers
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    # One CTA rotates all query and key heads of one token. Four lanes
    # per head each move eight contiguous BF16 pairs across the two halves.
    col = (tid % 4) * 8
    offset = Int64(row) * 32 + col
    co = cute.recast_tensor(loadvec(cos, offset, 8), Int32)
    si = cute.recast_tensor(loadvec(sin, offset, 8), Int32)
    head = tid // 4
    if head < qh:
        _rotate(q, oq, (Int64(row) * qh + head) * 64 + col, co, si, backward)
    else:
        _rotate(k, ok, (Int64(row) * kh + head - qh) * 64 + col, co, si, backward)


@cute.jit
def _launch(
    buffers: tuple,
    rows: Int32,
    qh: c.Constexpr,
    kh: c.Constexpr,
    backward: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    # Name the CUDA entry point at compile time, before CuTe snapshots the
    # launch options. The token count stays dynamic and appears in grid.x.
    direction = "backward" if c.const_expr(backward) else "forward"
    _rope_qk.set_name_prefix(
        f"loom_rope_{direction}_bf16_q{qh}_k{kh}_d64",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    _rope_qk(buffers, qh, kh, backward).launch(
        grid=(rows, 1, 1), block=((qh + kh) * 4, 1, 1), stream=stream
    )


def _run(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, backward: bool
) -> tuple[Tensor, Tensor]:
    q, k = q.contiguous(), k.contiguous()
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    _dispatch(
        _launch,
        q.view(-1, q.size(-2) * 64),
        (q, k, cos, sin, oq, ok),
        (q.shape[-2], k.shape[-2], backward),
    )
    return oq, ok


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor]:
        ctx.save_for_backward(cos, sin)
        return _run(q, k, cos, sin, False)

    @staticmethod
    def backward(
        ctx: FunctionCtx, dq: Tensor, dk: Tensor
    ) -> tuple[Tensor, Tensor, None, None]:
        cos, sin = ctx.saved_tensors
        return *_run(dq, dk, cos, sin, True), None, None


def rotary(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate split-half [batch, sequence, heads, 64] queries and keys."""
    if (
        q.ndim != 4
        or k.ndim != 4
        or q.shape[:2] != k.shape[:2]
        or q.size(-1) != 64
        or k.size(-1) != 64
        or q.size(-2) + k.size(-2) > 256
        or not q.is_cuda
        or any(
            t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, cos, sin)
        )
        or cos.shape != (*q.shape[:2], 32)
        or cos.shape != sin.shape
        or cos.requires_grad
        or sin.requires_grad
    ):
        raise ValueError(
            "expected CUDA BF16 queries and keys with fixed [batch, sequence, 32] rotation tables"
        )
    return _Rotary.apply(q, k, cos.contiguous(), sin.contiguous())
