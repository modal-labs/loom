"""Gated updates and input gradients for parallel BF16 residual streams."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .autograd import Function, FunctionCtx


def supports_streams(hidden: Tensor, streams: int) -> bool:
    # Each program covers one complete token without padding either axis.
    width = hidden.size(-1)
    return (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and hidden.numel() > 0
        and 0 < streams <= width <= 16384
        and streams & (streams - 1) == 0
        and width & (width - 1) == 0
    )


@triton.jit
def _inject(
    streams: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    out: tl.tensor,
    dg: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    stream = tl.arange(0, S)
    col = tl.arange(0, D)
    rows = token * S + stream
    idx = rows[:, None] * D + col[None, :]
    values = tl.load(streams + idx)
    u = tl.load(update + token * D + col)
    g = tl.load(gates + rows)
    if dg is None:
        tl.store(out + idx, values + g[:, None] * u[None, :])
    else:
        # Both adjoints use the same full-width output gradient.
        gate_grad = tl.sum((values * u[None, :]).to(tl.float32), 1)
        update_grad = tl.sum((values * g[:, None]).to(tl.float32), 0)
        tl.store(dg + rows, gate_grad)
        tl.store(out + token * D + col, update_grad)


class _Inject(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor], hidden: Tensor, update: Tensor, gates: Tensor
    ) -> Tensor:
        ctx.save_for_backward(update, gates)
        out = torch.empty_like(hidden)
        # Round the product to BF16 before adding the residual.
        _inject[(gates.numel() // gates.size(-1),)](
            hidden,
            update,
            gates,
            out,
            None,
            gates.size(-1),
            update.size(-1),
            enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor], grad: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        update, gates = ctx.saved_tensors
        du, dg = torch.empty_like(update), torch.empty_like(gates)
        _inject[(gates.numel() // gates.size(-1),)](
            grad.contiguous(),
            update,
            gates,
            du,
            dg,
            gates.size(-1),
            update.size(-1),
            enable_fp_fusion=False,
        )
        return grad, du, dg


def inject(hidden: Tensor, update: Tensor, gates: Tensor | None) -> Tensor:
    """Write the same update back to each residual stream with its own gate."""
    assert gates is not None
    if (
        supports_streams(hidden, gates.size(-1))
        and hidden.device == update.device == gates.device
        and hidden.dtype == update.dtype == gates.dtype
        and hidden.shape[:-1] == update.shape[:-1] == gates.shape[:-1]
        and hidden.size(-1) == gates.size(-1) * update.size(-1)
    ):
        return _Inject.apply(
            hidden.contiguous(), update.contiguous(), gates.contiguous()
        )
    return hidden + (gates.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)


@triton.jit
def _stream_grad(
    hidden: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    logits: tl.tensor,
    projected: tl.tensor,
    mixed: tl.tensor,
    residual: tl.tensor,
    out: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    # One normalized stream. Rebuild the gate instead of saving it per channel.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, D)
    idx = row * D + col
    x = tl.load(hidden + idx).to(tl.float32)
    r = tl.load(inv + row)
    w = tl.load(gain + (row % S) * D + col).to(tl.float32) + 1.0
    gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
    dy = (tl.load(mixed + (row // S) * D + col).to(tl.float32) / S).to(tl.bfloat16)
    # Combine the direct and projected paths before differentiating RMSNorm.
    # Disabling FMA preserves the BF16 product rounding on the direct path.
    dx = (tl.load(projected + idx) + dy * gate).to(tl.float32) * w
    dot = tl.sum(dx * x, 0) / D
    dh = (dx * r - x * (dot * (r * r * r))).to(tl.bfloat16)
    tl.store(out + idx, dh + tl.load(residual + idx))


def stream_grad(
    hidden: Tensor,
    gain: Tensor,
    inv: Tensor,
    logits: Tensor,
    projected: Tensor,
    mixed: Tensor,
    residual: Tensor,
) -> Tensor:
    """Differentiate a mean of gated, zero-centered RMS-normalized streams."""
    out = torch.empty_like(hidden)
    d = mixed.size(-1)
    _stream_grad[(inv.numel(),)](
        hidden,
        gain.contiguous(),
        inv,
        logits,
        projected,
        mixed.contiguous(),
        residual.contiguous(),
        out,
        hidden.size(-1) // d,
        d,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _normalize(
    hidden: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    out: tl.tensor,
    EPS: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, D)
    idx = row * D + col
    x = tl.load(hidden + idx).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    w = tl.load(gain + (row % S) * D + col).to(tl.float32) + 1.0
    tl.store(inv + row, r)
    tl.store(out + idx, (x * r * w).to(tl.bfloat16))


def normalize(
    hidden: Tensor, gain: Tensor, streams: int, eps: float
) -> tuple[Tensor, Tensor]:
    """RMS-normalize each stream and scale it by one plus its gain."""
    d = hidden.size(-1) // streams
    out = torch.empty_like(hidden)
    inv = hidden.new_empty((*hidden.shape[:-1], streams, 1), dtype=torch.float32)
    _normalize[(inv.numel(),)](
        hidden, gain.contiguous(), inv, out, eps, streams, d, enable_fp_fusion=False
    )
    return out, inv


@triton.jit
def _mix(
    x: tl.tensor,
    logits: tl.tensor,
    out: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, D)
    idx = (token * S + tl.arange(0, S))[:, None] * D + col[None, :]
    gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
    # Round each gated stream to BF16 before averaging.
    y = (tl.load(x + idx).to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + token * D + col, (tl.sum(y.to(tl.float32), 0) / S).to(tl.bfloat16))


def mix(x: Tensor, logits: Tensor, streams: int) -> Tensor:
    """Average the streams, each gated by the sigmoid of its logits."""
    d = x.size(-1) // streams
    out = x.new_empty((*x.shape[:-1], d))
    _mix[(out.numel() // d,)](x, logits, out, streams, d, enable_fp_fusion=False)
    return out


@triton.jit
def _gate_grad(
    hidden: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    logits: tl.tensor,
    mixed: tl.tensor,
    out: tl.tensor,
    normalized: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    stream = tl.arange(0, S)
    col = tl.arange(0, D)
    rows = token * S + stream
    idx = rows[:, None] * D + col[None, :]
    # Rebuild the normalized streams with the forward pass's rounding.
    w = tl.load(gain + stream[:, None] * D + col[None, :]).to(tl.float32) + 1.0
    x = tl.load(hidden + idx).to(tl.float32) * tl.load(inv + rows)[:, None]
    x = (x * w).to(tl.bfloat16)
    if normalized is not None:
        tl.store(normalized + idx, x)
    gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
    gate = gate.to(tl.float32)
    dy = (tl.load(mixed + token * D + col).to(tl.float32) / S).to(tl.bfloat16)
    dg = (dy.to(tl.float32)[None, :] * x.to(tl.float32)).to(tl.bfloat16)
    slope = ((1.0 - gate).to(tl.bfloat16).to(tl.float32) * gate).to(tl.bfloat16)
    tl.store(out + idx, (dg.to(tl.float32) * slope.to(tl.float32)).to(tl.bfloat16))


def gate_grad(
    hidden: Tensor,
    gain: Tensor,
    inv: Tensor,
    logits: Tensor,
    mixed: Tensor,
    *,
    keep_normalized: bool,
) -> tuple[Tensor, Tensor | None]:
    """Differentiate mix with respect to its logits from the unnormalized streams."""
    d = mixed.size(-1)
    out = torch.empty_like(hidden)
    normalized = torch.empty_like(hidden) if keep_normalized else None
    _gate_grad[(mixed.numel() // d,)](
        hidden,
        gain.contiguous(),
        inv,
        logits,
        mixed.contiguous(),
        out,
        normalized,
        hidden.size(-1) // d,
        d,
        enable_fp_fusion=False,
    )
    return out, normalized


@triton.jit
def _gain_grad(
    hidden: tl.tensor,
    inv: tl.tensor,
    logits: tl.tensor,
    projected: tl.tensor,
    mixed: tl.tensor,
    out: tl.tensor,
    tokens: int,
    S: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
) -> None:
    # A fixed block of tokens for one stream keeps the sum order deterministic.
    block = tl.program_id(0).to(tl.int64) // S
    stream = tl.program_id(0) % S
    col = tl.arange(0, D)
    acc = tl.zeros([D], tl.float32)
    for i in range(T):
        token = block * T + i
        if token < tokens:
            row = token * S + stream
            idx = row * D + col
            x = tl.load(hidden + idx).to(tl.float32) * tl.load(inv + row)
            gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
            dy = tl.load(mixed + token * D + col).to(tl.float32) / S
            dx = tl.load(projected + idx) + dy.to(tl.bfloat16) * gate
            acc += dx.to(tl.float32) * x
    tl.store(out + (block * S + stream) * D + col, acc)


def gain_grad(
    hidden: Tensor, inv: Tensor, logits: Tensor, projected: Tensor, mixed: Tensor
) -> Tensor:
    """Sum the normalized streams against the gradient that stream_grad scales."""
    d, block = mixed.size(-1), 32
    streams = hidden.size(-1) // d
    tokens = mixed.numel() // d
    blocks = -(-tokens // block)
    out = hidden.new_empty((blocks, hidden.size(-1)), dtype=torch.float32)
    _gain_grad[(blocks * streams,)](
        hidden,
        inv,
        logits,
        projected,
        mixed.contiguous(),
        out,
        tokens,
        streams,
        d,
        block,
        enable_fp_fusion=False,
    )
    return out.sum(0)
