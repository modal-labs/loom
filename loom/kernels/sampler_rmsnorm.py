from __future__ import annotations

import cutlass as c
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from torch import Tensor

from .autograd import Function, FunctionCtx
from .blockscaled_cast import _dispatch, loadvec, view


@cute.kernel
def _rmsnorm(
    buffers: tuple,
    width: c.Constexpr,
    threads: c.Constexpr,
    eps: c.Constexpr,
    fused: c.Constexpr,
) -> None:
    x, weight, residual, summed, out, rstd = buffers
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    base = Int64(row) * width
    count = width // (16 * threads)
    values = cute.make_rmem_tensor((16, count), c.BFloat16)
    even, odd = Float32(0), Float32(0)
    # The sampler accumulates even and odd lanes separately across both vectors.
    for i in c.range_constexpr(count):
        pos = base + (i * threads + tid) * 16
        v = loadvec(x, pos, 16)
        if c.const_expr(fused):
            skip = loadvec(residual, pos, 16)
            v.store(v.load() + skip.load())
            cute.autovec_copy(v, view(summed, pos, 16))
        for j in c.range_constexpr(8):
            a, b = Float32(v[2 * j]), Float32(v[2 * j + 1])
            even = cute.math.fma(a, a, even)
            odd = cute.math.fma(b, b, odd)
        values[None, i].store(v.load())
    total = cute.arch.warp_reduction_sum(even + odd)
    if c.const_expr(threads > 32):
        warps = threads // 32
        partial = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(warps), byte_alignment=4
        )
        if tid % 32 == 0:
            partial[tid // 32] = total
        cute.arch.sync_threads()
        total = partial[0]
        for i in c.range_constexpr(1, warps):
            total += partial[i]
    mean = cute.math.fma(total, Float32(1.0 / width), Float32(eps))
    scale = cute.math.rsqrt(mean, approx=True)
    if tid == 0:
        view(rstd, row, 1)[0] = scale
    for i in c.range_constexpr(count):
        col = (i * threads + tid) * 16
        gain = loadvec(weight, col, 16)
        for j in c.range_constexpr(16):
            prod = Float32(values[j, i]) * Float32(gain[j])
            values[j, i] = c.BFloat16(prod * scale)
        cute.autovec_copy(values[None, i], view(out, base + col, 16))


@cute.jit
def _launch(
    buffers: tuple,
    rows: Int32,
    width: c.Constexpr,
    eps: c.Constexpr,
    fused: c.Constexpr,
    stream: cuda.CUstream,
) -> None:
    threads = max(32, width // 32)
    _rmsnorm(buffers, width, threads, eps, fused).launch(
        grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream
    )


class SamplerNorm(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, x: Tensor, weight: Tensor, eps: float, residual: Tensor | None
    ) -> Tensor | tuple[Tensor, Tensor]:
        width = x.size(-1)
        x = x.contiguous()
        out = torch.empty_like(x)
        inv = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
        summed = torch.empty_like(x) if residual is not None else x
        _dispatch(
            _launch,
            x.view(-1, width),
            (x, weight, residual, summed, out, inv),
            (width, eps, residual is not None),
        )
        ctx.save_for_backward(summed, weight, inv)
        ctx.set_materialize_grads(False)
        return out if residual is None else (out, summed)

    @staticmethod
    def backward(
        ctx: FunctionCtx, dy: Tensor | None, dr: Tensor | None = None
    ) -> tuple[Tensor | None, Tensor | None, None, Tensor | None]:
        x, weight, inv = ctx.saved_tensors
        dx, dw, _, skip = ctx.needs_input_grad
        grad, gain = dr, None
        if dy is not None:
            grad, gain = torch.ops.aten._fused_rms_norm_backward(
                dy, x, [x.size(-1)], inv, weight, [dx or skip, dw]
            )
            if dr is not None and grad is not None:
                grad = grad + dr
        return grad if dx else None, gain, None, grad if skip else None
