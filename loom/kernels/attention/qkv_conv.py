"""Packed causal depthwise convolution with separate Q/K/V outputs.

One lane owns a channel or an adjacent pair. The interior grid omits row
masks. A second grid handles prefixes and short tails. Backward owns input
rows, including context-parallel history, so no gradients require atomics.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import cutlass as c
import cutlass.cute as cute
import numpy as np
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx
from ..blockscaled.common import _ptx, dispatch, loadvec, view
from .cp.exchange import HaloExchange
from .short_conv import _tile_plan


class _Config(NamedTuple):
    widths: tuple[int, int, int]
    taps: int
    silu: bool
    gdp_heads: int
    backward: bool
    train_taps: bool
    has_halo: bool
    packed: bool
    vec: int
    rows: int
    edge: bool


@lru_cache(maxsize=32)
def _plans(
    documents: tuple[int, ...],
    rows: int,
    history: int,
    has_halo: bool,
    prefix: int | None,
    backward: bool,
    stream: torch.cuda.Stream,
) -> tuple[Tensor, Tensor]:
    # Each packed document has a halo. For an explicitly sliced contiguous
    # shard, only the first local document can inherit rows from another rank.
    visible = np.full(len(documents), history if has_halo else 0, dtype=np.int32)
    if has_halo and prefix is not None:
        visible[0] = min(prefix, history)
        visible[1:] = 0
    plan = _tile_plan(documents, rows, visible if backward else 0)
    halo = visible[plan[:, 0]]
    if backward:
        plan[:, 3] -= halo
    # A forward output needs the preceding inputs. An input gradient also
    # needs the next outputs. The strip index fixes the tap reduction order.
    strips = np.arange(len(plan), dtype=np.int32)
    plan = np.column_stack((plan, strips, halo))
    first = plan[:, 3]
    inner = (first >= history) & (
        first + rows + (history if backward else 0) <= plan[:, 2]
    )

    def tensor(mask: np.ndarray) -> Tensor:
        return torch.from_numpy(plan[mask]).to(stream.device, non_blocking=True)

    return tensor(inner), tensor(~inner)


def _fma(a: Float32, b: Float32, acc: Float32) -> Float32:
    return _ptx(Float32, "fma.rn.f32 $0,$1,$2,$3;", "=f,f,f,f", a, b, acc)


def _silu(x: Float32) -> Float32:
    # Match the operation order and division mode of the previous Triton SiLU.
    return _ptx(
        Float32,
        "{ .reg .f32 y; mul.f32 y,$1,0fBFB8AA3B; ex2.approx.f32 y,y;"
        " add.f32 y,y,0f3F800000; div.full.f32 y,0f3F800000,y; mul.f32 $0,y,$1; }",
        "=f,f",
        x,
    )


def _dsilu(z: Float32, upstream: Float32) -> Float32:
    return _ptx(
        Float32,
        "{ .reg .f32 g,a,b; mul.f32 g,$1,0fBFB8AA3B; ex2.approx.f32 g,g;"
        " add.f32 g,g,0f3F800000; div.full.f32 g,0f3F800000,g;"
        " mul.rn.f32 a,$2,g; sub.rn.f32 b,0f3F800000,g;"
        " fma.rn.f32 b,b,$1,0f3F800000; mul.rn.f32 $0,a,b; }",
        "=f,f,f",
        z,
        upstream,
    )


def _add_product(acc: Float32, a: Float32, b: Float32) -> Float32:
    # Keep the product and addition separately rounded on both GPU families.
    return _ptx(
        Float32,
        "{ .reg .f32 p; mul.rn.f32 p,$2,$3; add.rn.f32 $0,$1,p; }",
        "=f,f,f,f",
        acc,
        a,
        b,
    )


@cute.jit
def _projection(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    row: Int64,
    col: Int32,
    cfg: c.Constexpr,
) -> tuple[cute.Pointer, Int32]:
    qw, kw, vw = cfg.widths
    ptr = q + row * qw + col
    stride = Int32(qw)
    if col >= qw:
        local = col - qw
        ptr = k + row * kw
        stride = Int32(kw)
        if col >= qw + kw:
            local = col - qw - kw
            ptr = v + row * vw
            stride = Int32(vw)
        if c.const_expr(cfg.gdp_heads != 0):
            # GDP checkpoints store [head, update, channel]. Write directly
            # in scan order and use the same permutation to read dK and dV.
            updates = kw // qw
            dim = stride // (cfg.gdp_heads * updates)
            head = local // dim
            local = (
                head % updates * cfg.gdp_heads + head // updates
            ) * dim + local % dim
        ptr = ptr + local
    if c.const_expr(cfg.vec == 2):
        ptr = ptr.align(4)
        stride = cute.assume(stride, divby=2)
    return ptr, stride


@cute.jit
def _dot(
    samples: cute.Tensor, weights: cute.Tensor, i: c.Constexpr, cfg: c.Constexpr
) -> cute.Tensor:
    # Blackwell has packed FP32 multiply-adds. Scalar FMA has the same
    # rounding and also covers Hopper and unpaired channels.
    vec, taps = cfg.vec, cfg.taps
    acc = cute.make_rmem_tensor(vec, Float32)
    acc.fill(0.0)
    for t in c.range_constexpr(taps):
        if c.const_expr(cfg.packed):
            a = (Float32(samples[0, i + t]), Float32(samples[1, i + t]))
            b = (Float32(weights[t]), Float32(weights[taps + t]))
            pair = cute.arch.fma_packed_f32x2(a, b, (acc[0], acc[1]))
            acc[0] = pair[0]
            acc[1] = pair[1]
        else:
            for j in c.range_constexpr(vec):
                acc[j] = _fma(
                    Float32(samples[j, i + t]), Float32(weights[j * taps + t]), acc[j]
                )
    return acc


@cute.jit
def _forward(
    samples: cute.Tensor,
    weights: cute.Tensor,
    proj: cute.Pointer,
    stride: Int32,
    first: Int32,
    count: Int32,
    cfg: c.Constexpr,
) -> None:
    for i in c.range_constexpr(cfg.rows):
        acc = _dot(samples, weights, i, cfg)
        values = cute.make_rmem_tensor(cfg.vec, proj.dtype)
        for j in c.range_constexpr(cfg.vec):
            value = _silu(acc[j]) if c.const_expr(cfg.silu) else acc[j]
            values[j] = value.to(proj.dtype)
        if c.const_expr(cfg.edge):
            if first + i < count:
                cute.autovec_copy(values, view(proj, i * stride, cfg.vec))
        else:
            cute.autovec_copy(values, view(proj, i * stride, cfg.vec))


@cute.jit
def _backward(
    samples: cute.Tensor,
    weights: cute.Tensor,
    proj: cute.Pointer,
    stride: Int32,
    dx: cute.Pointer,
    dh: cute.Pointer,
    dw: cute.Pointer,
    desc: cute.Tensor,
    col: Int32,
    cfg: c.Constexpr,
) -> None:
    rows, vec, taps, width = cfg.rows, cfg.vec, cfg.taps, sum(cfg.widths)
    doc, start, count, first, strip = desc[0], desc[1], desc[2], desc[3], desc[4]
    out = dx + (Int64(start) + first) * width + col
    last = taps - 1
    grads = cute.make_rmem_tensor((vec, rows + last), proj.dtype)
    if c.const_expr(cfg.edge):
        grads.fill(proj.dtype(0.0))
    for i in c.range_constexpr(rows + last):
        if c.const_expr(cfg.edge):
            if first + i >= 0 and first + i < count:
                cute.autovec_copy(view(proj, i * stride, vec), grads[None, i])
        else:
            cute.autovec_copy(view(proj, i * stride, vec), grads[None, i])

    # Ring of consecutive preactivation gradients. Reconstruct SiLU with
    # the same rounding as a saved preactivation, reusing the inputs for dW.
    ds = cute.make_rmem_tensor((vec, taps), Float32)
    partial = cute.make_rmem_tensor((vec, taps), Float32)
    partial.fill(0.0)
    for i in c.range_constexpr(rows + last):
        if c.const_expr(cfg.silu):
            acc = _dot(samples, weights, i, cfg)
        for j in c.range_constexpr(vec):
            grad = Float32(grads[j, i])
            if c.const_expr(cfg.silu):
                grad = _dsilu(Float32(acc[j].to(proj.dtype)), grad)
                if c.const_expr(cfg.edge):
                    # A padded preactivation can overflow even with finite inputs.
                    if first + i < 0 or first + i >= count:
                        grad = Float32(0.0)
            ds[j, i % taps] = grad
        if c.const_expr(i >= last):
            delta = cute.make_rmem_tensor(vec, Float32)
            delta.fill(0.0)
            for t in c.range_constexpr(taps):
                slot = (i - last + t) % taps
                tap = last - t
                if c.const_expr(cfg.packed):
                    g = (ds[0, slot], ds[1, slot])
                    coeff = (Float32(weights[tap]), Float32(weights[taps + tap]))
                    d = cute.arch.add_packed_f32x2(
                        (delta[0], delta[1]), cute.arch.mul_packed_f32x2(g, coeff)
                    )
                    delta[0] = d[0]
                    delta[1] = d[1]
                    if c.const_expr(cfg.train_taps):
                        src = (Float32(samples[0, i]), Float32(samples[1, i]))
                        p = cute.arch.add_packed_f32x2(
                            (partial[0, tap], partial[1, tap]),
                            cute.arch.mul_packed_f32x2(g, src),
                        )
                        partial[0, tap] = p[0]
                        partial[1, tap] = p[1]
                else:
                    for j in c.range_constexpr(vec):
                        g = ds[j, slot]
                        delta[j] = _add_product(
                            delta[j], g, Float32(weights[j * taps + tap])
                        )
                        if c.const_expr(cfg.train_taps):
                            partial[j, tap] = _add_product(
                                partial[j, tap], g, Float32(samples[j, i])
                            )
            result = cute.make_rmem_tensor(vec, dx.dtype)
            result.store(delta.load().to(dx.dtype))
            if c.const_expr(cfg.edge):
                pos = first + i - last
                if pos >= 0 and pos < count:
                    cute.autovec_copy(result, view(out, (i - last) * width, vec))
                if c.const_expr(cfg.has_halo):
                    if pos < 0:
                        offset = (Int64(doc) * last + pos + last) * width + col
                        cute.autovec_copy(result, view(dh, offset, vec))
            else:
                cute.autovec_copy(result, view(out, (i - last) * width, vec))
    if c.const_expr(cfg.train_taps):
        for t in c.range_constexpr(taps):
            cute.autovec_copy(
                partial[None, t], view(dw, (Int64(strip) * taps + t) * width + col, vec)
            )


@cute.kernel
def _conv(p: tuple, cfg: c.Constexpr) -> None:
    plan, x, w, halo, q, k, v, dx, dh, dw = p
    width, vec, taps = sum(cfg.widths), cfg.vec, cfg.taps
    tile, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    blocks = (width + 64 * vec - 1) // (64 * vec)
    col = (tile % blocks * 64 + tid) * vec
    desc = view(plan, Int64(tile // blocks) * 6, 6)
    doc, start, count, first, history = desc[0], desc[1], desc[2], desc[3], desc[5]
    if col < width:
        row = Int64(start) + first
        proj, stride = _projection(q, k, v, row, col, cfg)
        weights = loadvec(w, col * taps, vec * taps)

        # Each source can affect the next taps-1 outputs in backward.
        last = taps - 1
        size = cfg.rows + last + (last if c.const_expr(cfg.backward) else 0)
        samples = cute.make_rmem_tensor((vec, size), q.dtype)
        if c.const_expr(not cfg.backward or cfg.silu or cfg.train_taps):
            data = x + row * width + col
            if c.const_expr(cfg.edge):
                samples.fill(x.dtype(0.0))
            for i in c.range_constexpr(size):
                pos = first + i - last
                if c.const_expr(cfg.edge):
                    if pos >= 0 and pos < count:
                        cute.autovec_copy(
                            view(data, (i - last) * width, vec), samples[None, i]
                        )
                    if c.const_expr(cfg.has_halo):
                        if pos < 0 and pos >= -history:
                            offset = (Int64(doc) * last + pos + last) * width + col
                            cute.autovec_copy(view(halo, offset, vec), samples[None, i])
                else:
                    cute.autovec_copy(
                        view(data, (i - last) * width, vec), samples[None, i]
                    )
        if c.const_expr(cfg.backward):
            _backward(samples, weights, proj, stride, dx, dh, dw, desc, col, cfg)
        else:
            _forward(samples, weights, proj, stride, first, count, cfg)


@cute.jit
def _launch(p: tuple, strips: Int32, cfg: c.Constexpr, stream: cuda.CUstream) -> None:
    direction = "backward" if c.const_expr(cfg.backward) else "forward"
    _conv.set_name_prefix(
        f"loom_qkv_conv_{direction}",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    block = 64 * cfg.vec
    blocks = (sum(cfg.widths) + block - 1) // block
    _conv(p, cfg).launch(grid=(strips * blocks, 1, 1), block=(64, 1, 1), stream=stream)


class _Context(FunctionCtx[Tensor | None, Tensor, Tensor | None]):
    exchange: HaloExchange
    documents: tuple[int, ...]
    silu: bool
    gdp_heads: int
    prefix: int | None


def _run(
    ctx: _Context,
    x: Tensor | None,
    weight: Tensor,
    halo: Tensor | None,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dx: Tensor | None = None,
    dh: Tensor | None = None,
) -> Tensor | None:
    backward = dx is not None
    has_halo = dh is not None if backward else halo is not None
    train_taps = backward and ctx.needs_input_grad[1]
    widths = (q.size(-1), k.size(-1), v.size(-1))
    taps = weight.size(-1)
    rows = 16 if backward else 32
    plans = _plans(
        ctx.documents,
        rows,
        taps - 1,
        has_halo,
        ctx.prefix,
        backward,
        torch.cuda.current_stream(q.device),
    )
    partial = (
        q.new_empty((sum(map(len, plans)), taps, sum(widths)), dtype=torch.float32)
        if train_taps
        else None
    )
    # A pair must stay inside its projection, including GDP's update groups.
    group = ctx.gdp_heads * (widths[1] // widths[0]) if ctx.gdp_heads else 1
    paired = (
        widths[0] % 2 == 0
        and all(w % (2 * group) == 0 for w in widths[1:])
        and all(t.data_ptr() % 4 == 0 for t in (q, k, v))
    )
    packed = paired and backward and training_gpu_family(q.device) == "blackwell"
    for edge, plan in enumerate(plans):
        cfg = _Config(
            widths,
            taps,
            ctx.silu,
            ctx.gdp_heads,
            backward,
            train_taps,
            has_halo,
            packed,
            2 if paired else 1,
            rows,
            bool(edge),
        )
        dispatch(_launch, plan, (plan, x, weight, halo, q, k, v, dx, dh, partial), cfg)
    if partial is None:
        return None
    # Flatten to keep unit tap stride even for a single-tap filter.
    return partial.sum(0).T.flatten().view_as(weight).to(weight.dtype)


class QKVConv(Function):
    """Fuse a packed causal convolution, optional SiLU and Q/K/V layout."""

    @staticmethod
    def forward(
        ctx: _Context,
        x: Tensor,
        weight: Tensor,
        widths: tuple[int, int, int],
        exchange: HaloExchange,
        documents: tuple[int, ...],
        silu: bool,
        gdp_heads: int,
        prefix: int | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        channels = sum(widths)
        if x.shape != (1, sum(documents), channels):
            raise ValueError(
                "Expected one packed QKV row matching the document lengths"
            )
        if (
            weight.shape[:-1] not in ((channels,), (channels, 1))
            or weight.size(-1) != exchange.size + 1
        ):
            raise ValueError(
                "Expected one depthwise filter per channel and taps-1 halo rows"
            )
        ctx.exchange, ctx.documents = exchange, documents
        ctx.silu, ctx.gdp_heads, ctx.prefix = silu, gdp_heads, prefix
        x, weight = x.contiguous(), weight.contiguous()
        halo = exchange.fetch(x)
        if halo is not None:
            halo = halo.contiguous()
        # Without fused SiLU or tap gradients, dX depends only on the filter
        # and output gradients. In particular, frozen GDP can release QKV.
        save = silu or ctx.needs_input_grad[1]
        ctx.save_for_backward(x if save else None, weight, halo if save else None)
        q, k, v = (x.new_empty(*x.shape[:2], width) for width in widths)
        _run(ctx, x, weight, halo, q, k, v)
        return q, k, v

    @staticmethod
    def backward(
        ctx: _Context, dq: Tensor, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor | None, ...]:
        x, weight, halo = ctx.saved_tensors
        dx = dq.new_empty(*dq.shape[:2], weight.size(0))
        dh = ctx.exchange.empty_grad(dx)
        if dh is not None and ctx.prefix is not None:
            # The caller still owes a reverse exchange for masked prefix rows.
            dh.zero_()
        dw = _run(
            ctx,
            x,
            weight,
            halo,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            dx,
            dh,
        )
        ctx.exchange.add_grad(dx, dh)
        return dx, dw, None, None, None, None, None, None
