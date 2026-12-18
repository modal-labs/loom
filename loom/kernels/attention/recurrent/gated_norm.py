"""Fixed row reductions for RMSNorm with an output gate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...autograd import Function, FunctionCtx
from ...triton_utils import next_power_of_2


@triton.jit
def _gate(
    X: tl.tensor,
    Z: tl.tensor,
    W: tl.tensor,
    DY: tl.tensor,
    OUT: tl.tensor,
    DZ: tl.tensor,
    DW: tl.tensor,
    rows: int,
    eps: float,
    SILU: tl.constexpr,
    GATE_FIRST: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
) -> None:
    # A fixed tile keeps the FP32 reduction tree independent of the pack.
    pid = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    repeats = 1
    if DW is not None:
        # Accumulate one FP32 partial per program in a fixed order.
        dw = tl.zeros((BLOCK,), tl.float32)
        repeats = tl.cdiv(
            tl.cdiv(rows // HEADS, ROWS) - pid // HEADS, tl.num_programs(0) // HEADS
        )
    for step in range(repeats):
        tile = pid + step * tl.num_programs(0)
        if DW is not None:
            # Each program reduces rows for a single gain vector.
            i = (
                tile.to(tl.int64) // HEADS * ROWS + tl.arange(0, ROWS)
            ) * HEADS + pid % HEADS
        else:
            i = tile.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        offsets = i[:, None] * D + j[None, :]
        valid = (i[:, None] < rows) & (j[None, :] < D)
        x = tl.load(X + offsets, valid, 0.0).to(tl.float32)
        z = tl.load(Z + offsets, valid, 0.0).to(tl.float32)
        if HEADS == 1:
            w = tl.load(W + j, j < D, 0.0).to(tl.float32)[None, :]
        else:
            index = (i % HEADS)[:, None] * D + j[None, :]
            w = tl.load(W + index, valid, 0.0).to(tl.float32)
        sigmoid = tl.sigmoid(z)
        gate = z * sigmoid if SILU else sigmoid
        y = x * gate if GATE_FIRST else x
        inv = 1.0 / tl.sqrt(tl.sum(y * y, 1) / D + eps)
        norm = y * inv[:, None]
        if DY is None:
            result = norm * w if GATE_FIRST else norm * w * gate
        else:
            dy = tl.load(DY + offsets, valid, 0.0).to(tl.float32)
            if DW is not None:
                dw += tl.sum(dy * norm if GATE_FIRST else dy * norm * gate, 0)
            slope = sigmoid * (1.0 - sigmoid)
            if SILU:
                slope = sigmoid + z * slope
            dn = dy * w if GATE_FIRST else dy * w * gate
            dot = tl.sum(dn * norm, 1) / D
            dx = (dn - norm * dot[:, None]) * inv[:, None]
            dz = dx * x * slope if GATE_FIRST else dy * norm * w * slope
            tl.store(DZ + offsets, dz, valid)
            result = dx * gate if GATE_FIRST else dx
        tl.store(OUT + offsets, result, valid)
    if DW is not None:
        tl.store(DW + pid * D + j, dw, j < D)


def _run(
    x: Tensor,
    z: Tensor,
    gain: Tensor,
    eps: float,
    silu: bool,
    gate_first: bool,
    dy: Tensor | None = None,
    need_gain_grad: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    width = x.size(-1)
    if gain.numel() not in (width, x.size(-2) * width):
        raise ValueError("Expected shared or per-head RMSNorm weights")
    rows = x.numel() // width
    block = next_power_of_2(width)
    tile = max(1, 2048 // block)
    heads = gain.numel() // width
    if need_gain_grad:
        programs = heads * min(triton.cdiv(rows // heads, tile), max(1, 1024 // heads))
    else:
        programs = triton.cdiv(rows, tile)
    partials = (
        x.new_empty((programs, width), dtype=torch.float32) if need_gain_grad else None
    )
    out = torch.empty_like(x)
    dz = torch.empty_like(z) if dy is not None else None
    with torch.cuda.device(x.device):
        _gate[(programs,)](
            x,
            z,
            gain,
            dy,
            out,
            dz,
            partials,
            rows,
            eps,
            silu,
            gate_first,
            heads,
            width,
            block,
            tile,
            num_warps=4,
        )
    dg = (
        partials.view(-1, gain.numel()).sum(0).view_as(gain).to(gain.dtype)
        if partials is not None
        else None
    )
    return out, dz, dg


class _GateContext(FunctionCtx[Tensor, Tensor, Tensor]):
    eps: float
    silu: bool
    gate_first: bool


class GatedNorm(Function):
    @staticmethod
    def forward(
        ctx: _GateContext,
        x: Tensor,
        z: Tensor,
        gain: Tensor,
        eps: float,
        silu: bool,
        gate_first: bool,
    ) -> Tensor:
        ctx.eps, ctx.silu, ctx.gate_first = eps, silu, gate_first
        ctx.save_for_backward(x, z, gain)
        return _run(x, z, gain, eps, silu, gate_first)[0]

    @staticmethod
    def backward(
        ctx: _GateContext, dy: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor | None, None, None, None]:
        x, z, gain = ctx.saved_tensors
        dx, dz, dg = _run(
            x,
            z,
            gain,
            ctx.eps,
            ctx.silu,
            ctx.gate_first,
            dy.contiguous(),
            ctx.needs_input_grad[2],
        )
        return dx, dz, dg, None, None, None


@triton.jit
def _l2(
    X: tl.tensor,
    RSTD: tl.tensor,
    DY: tl.tensor,
    OUT: tl.tensor,
    rows: int,
    D: tl.constexpr,
    ROWS: tl.constexpr,
) -> None:
    i = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    offsets = i[:, None] * D + tl.arange(0, D)[None, :]
    mask = i < rows
    x = tl.load(X + offsets, mask[:, None], 0.0).to(tl.float32)
    if DY is None:
        inv = tl.rsqrt(tl.sum(x * x, 1) + 1.0e-6)
        tl.store(RSTD + i, inv, mask)
        result = x * inv[:, None]
    else:
        # As in FlashQLA, X here is the rounded normalized vector.
        inv = tl.load(RSTD + i, mask, 0.0)
        dy = tl.load(DY + offsets, mask[:, None], 0.0).to(tl.float32)
        result = (dy - x * tl.sum(dy * x, 1)[:, None]) * inv[:, None]
    tl.store(OUT + offsets, result, mask[:, None])


class GatedDeltaL2Norm(Function):
    """Fix the Q/K reduction across training shards and streaming prefixes."""

    @staticmethod
    def forward(ctx: FunctionCtx[Tensor, Tensor], x: Tensor) -> Tensor:
        x = x.contiguous()
        rows = x.numel() // x.size(-1)
        inv = x.new_empty(rows, dtype=torch.float32)
        y = torch.empty_like(x)
        _l2[(triton.cdiv(rows, 16),)](
            x, inv, None, y, rows, x.size(-1), 16, num_warps=4
        )
        ctx.save_for_backward(y, inv)
        return y

    @staticmethod
    def backward(ctx: FunctionCtx[Tensor, Tensor], dy: Tensor) -> Tensor:
        y, inv = ctx.saved_tensors
        dx = torch.empty_like(y)
        rows = inv.numel()
        _l2[(triton.cdiv(rows, 16),)](
            y, inv, dy.contiguous(), dx, rows, y.size(-1), 16, num_warps=4
        )
        return dx
