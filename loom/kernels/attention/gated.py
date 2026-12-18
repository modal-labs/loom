"""Per-channel sigmoid gates for attention, with optional attention sinks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx


def _gate(output: Tensor, gate: Tensor) -> Tensor:
    # Fix the head width so Inductor can vectorize even interleaved gates.
    if torch.compiler.is_compiling():
        torch._dynamo.mark_static(gate, -1)
        torch._dynamo.mark_static(output, -1)
    return output * gate.sigmoid()


_compiled_gate = torch.compile(
    _gate, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


def sigmoid_gate(output: Tensor, gate: Tensor) -> Tensor:
    """Gate attention per channel, rounding the sigmoid before multiplication."""
    apply_gate = _compiled_gate if gate.is_cuda else _gate
    return apply_gate(output.view_as(gate), gate).flatten(-2)


@triton.jit
def _gate_sink(
    X: tl.tensor,
    Logsum: tl.tensor,
    Sink: tl.tensor,
    Gate: tl.tensor,
    Out: tl.tensor,
    Dy: tl.tensor,
    Dlse: tl.tensor,
    Dsink: tl.tensor,
    Dg: tl.tensor,
    Rows: tl.tensor,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < Rows
    i = row[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
    lse = tl.load(Logsum + row, valid, 0.0).to(tl.float32)
    sink = tl.load(Sink + row, valid, 0.0).to(tl.float32)
    gate = tl.load(Gate + i, valid[:, None], 0.0).to(tl.float32)
    x = tl.load(X + i, valid[:, None], 0.0).to(tl.float32)
    mass = tl.sigmoid(lse - sink)
    g = tl.sigmoid(gate)
    if Dy is None:
        # Inkling decode applies the per-channel gate before the head mass.
        tl.store(Out + i, x * g * mass[:, None], valid[:, None])
    else:
        dy = tl.load(Dy + i, valid[:, None], 0.0).to(tl.float32)
        dlse = tl.sum((dy * g) * x, 1) * mass * (1.0 - mass)
        tl.store(Dlse + row, dlse, valid)
        tl.store(Dsink + row, -dlse, valid)
        tl.store(Dg + i, (dy * (x * mass[:, None])) * g * (1.0 - g), valid[:, None])
        tl.store(Out + i, dy * g * mass[:, None], valid[:, None])


class _GatedAttention(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, x: Tensor, lse: Tensor, sink: Tensor, gate: Tensor
    ) -> Tensor:
        x, lse, sink, gate = (t.contiguous() for t in (x, lse, sink, gate))
        ctx.save_for_backward(x, lse, sink, gate)
        out = torch.empty_like(gate)
        _gate_sink[(triton.cdiv(lse.numel(), 8),)](
            x, lse, sink, gate, out, None, None, None, None, lse.numel(), x.size(-1), 8
        )
        return out

    @staticmethod
    def backward(ctx: FunctionCtx, dy: Tensor) -> tuple[Tensor, ...]:
        x, lse, sink, gate = ctx.saved_tensors
        dx, dl, ds, dg = map(torch.empty_like, (x, lse, sink, gate))
        _gate_sink[(triton.cdiv(lse.numel(), 8),)](
            x,
            lse,
            sink,
            gate,
            dx,
            dy.contiguous(),
            dl,
            ds,
            dg,
            lse.numel(),
            x.size(-1),
            8,
        )
        return dx, dl, ds, dg


def gated_attention(output: Tensor, lse: Tensor, sink: Tensor, gate: Tensor) -> Tensor:
    """Gate [B,T,H,D] attention using per-head sink logits and per-channel gates."""
    if output.is_cuda and output.size(-1) == 128 and gate.dtype == output.dtype:
        with torch.cuda.device(output.device):
            return _GatedAttention.apply(output, lse, sink, gate)
    mass = (lse - sink.float()).sigmoid()
    gated = output.float().flatten(-2) * gate.float().sigmoid()
    gated = (gated.view_as(output) * mass[..., None]).flatten(-2)
    return gated.to(output.dtype)
