"""SwiGLU for separate dense projections, with the MoE preactivation layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ..numerics import DType
from .autograd import Function, FunctionCtx
from .moe.activation import _decode_blocks, _gate_terms
from .moe.gated_mxfp8_backward import _save_preact_mxfp8


@triton.jit
def _dense_swiglu(
    Gate: tl.tensor,
    Up: tl.tensor,
    Act: tl.tensor,
    Values: tl.tensor,
    Scales: tl.tensor,
    size: tl.tensor,
    ACTIVATION: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    g = tl.load(Gate + idx, idx < size, 0).to(tl.float32)
    u = tl.load(Up + idx, idx < size, 0).to(tl.float32)
    if Scales is not None:
        _save_preact_mxfp8(Values, Scales, g, u, base, size, TILE)
    gate, up, _, _ = _gate_terms(g, u, ACTIVATION, False)
    tl.store(Act + idx, gate * up, idx < size)


@triton.jit
def _dense_swiglu_backward(
    First: tl.tensor,
    Second: tl.tensor,
    Grad: tl.tensor,
    GradLoRA: tl.tensor,
    DGate: tl.tensor,
    DUp: tl.tensor,
    Replay: tl.tensor,
    size: tl.tensor,
    COMPRESSED: tl.constexpr,
    ACTIVATION: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    valid = idx < size
    if COMPRESSED:
        pair = base * 2 + tl.arange(0, TILE * 2)
        values = tl.load(First + pair, pair // 2 < size, 0.0).to(tl.float32)
        group = base // 16 + tl.arange(0, TILE // 16)
        scales = tl.load(Second + group, group < size // 16, 0).to(tl.int32)
        mixed = _decode_blocks(values.reshape(TILE // 16, 32), scales)
        g, u = tl.split(mixed.reshape(TILE, 2))
    else:
        g = tl.load(First + idx, valid, 0).to(tl.float32)
        u = tl.load(Second + idx, valid, 0).to(tl.float32)
    dy = tl.load(Grad + idx, valid, 0)
    if GradLoRA is not None:
        dy += tl.load(GradLoRA + idx, valid, 0)
    gate, up, dg, du = _gate_terms(g, u, ACTIVATION, True)
    tl.store(DGate + idx, dy.to(tl.float32) * up * dg, valid)
    tl.store(DUp + idx, dy.to(tl.float32) * gate * du, valid)
    if Replay is not None:
        tl.store(Replay + idx, gate * up, valid)


class _SwiGLUContext(FunctionCtx[Tensor, Tensor, Tensor | None, *tuple[Tensor, ...]]):
    widths: tuple[int, ...]
    compressed: bool
    activation: str


class SwiGLU(Function):
    """Fuse the down projection or its adapter's A so backward replays their input."""

    @staticmethod
    def forward(
        ctx: _SwiGLUContext,
        gate: Tensor,
        up: Tensor,
        save: DType,
        activation: str,
        widths: tuple[int, ...],
        ends: tuple[Tensor, ...],
        down: Tensor | None,
        *down_a: Tensor,
    ) -> tuple[Tensor, ...]:
        ctx.widths = widths
        rows, width = gate.shape
        ctx.activation = activation
        ctx.compressed = save == DType.MXFP8
        values = scales = None
        if ctx.compressed:
            if width % 16:
                raise ValueError("MXFP8 saves require a multiple of 16 gate/up pairs")
            values = gate.new_empty((rows, 2 * width), dtype=torch.float8_e4m3fn)
            scales = gate.new_empty((rows, width // 16), dtype=torch.uint8)
            ctx.save_for_backward(values, scales, down, *down_a, *ends)
        else:
            ctx.save_for_backward(gate, up, down, *down_a, *ends)
        act = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _dense_swiglu[(triton.cdiv(act.numel(), 512),)](
                gate,
                up,
                act,
                values,
                scales,
                act.numel(),
                ctx.activation,
                512,
                num_warps=1 if ctx.compressed else 4,
            )
        if down is not None:
            return (F.linear(act, down),)
        if ends:
            lows = (
                F.grouped_mm(x, a.transpose(1, 2), offs=offsets)
                for x, a, offsets in zip(act.split(widths), down_a, ends, strict=True)
            )
            return act, *lows
        return (act, act @ down_a[0].T) if down_a else (act,)

    @staticmethod
    def backward(
        ctx: _SwiGLUContext, grad: Tensor, *dlows: Tensor
    ) -> tuple[Tensor | None, ...]:
        first, second, down, *saved = ctx.saved_tensors
        n = len(ctx.widths)
        down_a, ends = saved[:n], saved[n:]
        dy, grad = grad, (grad if down is None else grad @ down).contiguous()
        dgate, dup = torch.empty_like(grad), torch.empty_like(grad)
        delta = None
        if ends:
            parts = [
                F.grouped_mm(dl.contiguous(), a, offs=offsets)
                for dl, a, offsets in zip(dlows, down_a, ends, strict=True)
            ]
            delta = parts[0] if len(parts) == 1 else torch.cat(parts)
            del parts
        elif down_a:
            delta = dlows[0] @ down_a[0]
        replay = torch.empty_like(grad) if any(ctx.needs_input_grad[6:]) else None
        with torch.cuda.device(grad.device):
            _dense_swiglu_backward[(triton.cdiv(grad.numel(), 512),)](
                first,
                second,
                grad,
                delta,
                dgate,
                dup,
                replay,
                grad.numel(),
                ctx.compressed,
                ctx.activation,
                512,
            )
        if replay is None:
            return dgate, dup, None, None, None, None, None, *[None] * len(down_a)
        if down is not None:
            return dgate, dup, None, None, None, None, dy.T @ replay
        if ends:
            da = [
                F.grouped_mm(dl.T, x, offs=offsets)
                for dl, x, offsets in zip(
                    dlows, replay.split(ctx.widths), ends, strict=True
                )
            ]
        else:
            da = [dlows[0].T @ replay]
        return dgate, dup, None, None, None, None, None, *da
