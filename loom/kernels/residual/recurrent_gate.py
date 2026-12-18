"""Frozen low-rank recurrent gates with an FP32 residual stream."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _gate_features(
    X: tl.tensor,
    Message: tl.tensor,
    Pair: tl.tensor,
    DX: tl.tensor,
    DM: tl.tensor,
    Eps: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    idx = row * H + c
    j = row * 2 * H + c
    # Normalize the two streams independently and pack them for one GEMM.
    # Backward adds this projection path to the direct gradients from the mix.
    for i in tl.static_range(2):
        x = tl.load((X, Message)[i] + idx, c < H, 0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / H + Eps)
        value = x * inv
        if DX is None:
            tl.store(Pair + j + i * H, value, c < H)
        else:
            g = tl.load(Pair + j + i * H, c < H, 0.0).to(tl.float32)
            d = (DX, DM)[i] + idx
            grad = tl.load(d, c < H, 0.0)
            correction = tl.sum(g * value, 0) / H
            tl.store(d, grad + (g - value * correction) * inv, c < H)


@triton.jit
def _gate_mix(
    X: tl.tensor,
    Message: tl.tensor,
    Gates: tl.tensor,
    Norm: tl.tensor,
    Out: tl.tensor,
    DG: tl.tensor,
    DX: tl.tensor,
    DM: tl.tensor,
    Eps: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    # Reduce the mixed stream in tiles, keeping values in registers for
    # the RMSNorm gain or its adjoint. No intermediate FP32 stream is saved.
    square = tl.zeros((BLOCK,), tl.float32)
    dot = tl.zeros((BLOCK,), tl.float32)
    chunks = ()
    col = tl.arange(0, BLOCK)
    for tile in tl.static_range(tl.cdiv(H, BLOCK)):
        c = tile * BLOCK + col
        j = row * 2 * H + c
        idx = row * H + c
        x = tl.load(X + idx, c < H, 0.0).to(tl.float32)
        m = tl.load(Message + idx, c < H, 0.0).to(tl.float32)
        a = libdevice.tanh(tl.load(Gates + j, c < H, 0.0))
        b = libdevice.tanh(tl.load(Gates + j + H, c < H, 0.0))
        weight = tl.load(Norm + c, c < H, 0.0).to(tl.float32)
        stream = x * (1.0 - b) + m * a
        square += stream * stream
        if DG is None:
            chunks += ((stream, weight),)
        else:
            g = tl.load(Out + idx, c < H, 0.0).to(tl.float32) * weight
            dot += g * stream
            chunks += ((stream, g, x, m, a, b),)
    inv = tl.rsqrt(tl.sum(square, 0) / H + Eps)
    correction = tl.sum(dot, 0) * inv * inv / H
    for tile in tl.static_range(tl.cdiv(H, BLOCK)):
        c = tile * BLOCK + col
        idx = row * H + c
        if DG is None:
            y, w = chunks[tile]
            tl.store(Out + idx, y * inv * w, c < H)
        else:
            y, dy, x1, m1, gain, forget = chunks[tile]
            j = row * 2 * H + c
            dt = (dy - y * correction) * inv
            tl.store(DG + j, dt * m1 * (1.0 - gain * gain), c < H)
            tl.store(DG + j + H, -dt * x1 * (1.0 - forget * forget), c < H)
            tl.store(DX + idx, dt * (1.0 - forget), c < H)
            tl.store(DM + idx, dt * gain, c < H)


class _GateContext(FunctionCtx):
    eps: float


@triton.jit
def _latent_grad(
    DG: tl.tensor,
    Weights: tl.tensor,
    DZ: tl.tensor,
    rows: tl.tensor,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
) -> None:
    # One CTA owns the entire reduction. cuBLAS can split K differently
    # as the number of rows changes, even with deterministic mode enabled.
    row = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)
    col = tl.program_id(1) * N + tl.arange(0, N)
    grad = tl.zeros((M, N), tl.float32)
    for i in range(tl.cdiv(WIDTH, K)):
        k = i * K + tl.arange(0, K)
        dy = tl.load(
            DG + row[:, None] * WIDTH + k[None, :],
            (row[:, None] < rows) & (k[None, :] < WIDTH),
            0.0,
        )
        w = tl.load(
            Weights + k[:, None] * RANK + col[None, :],
            (k[:, None] < WIDTH) & (col[None, :] < RANK),
            0.0,
        )
        grad = tl.dot(dy, w.to(tl.float32), grad, input_precision="ieee")
    tl.store(
        DZ + row[:, None] * RANK + col[None, :],
        grad,
        (row[:, None] < rows) & (col[None, :] < RANK),
    )


class FrozenRecurrentGate(Function):
    """Mix equally shaped contiguous FP32 streams using frozen BF16 weights."""

    @staticmethod
    def forward(
        ctx: _GateContext,
        x: Tensor,
        message: Tensor,
        down: Tensor,
        weights: Tensor,
        norm: Tensor,
        eps: float,
    ) -> Tensor:
        h = x.size(-1)
        if message.shape != x.shape or norm.shape != (h,) or weights.size(0) != 2 * h:
            raise ValueError("Recurrent gate widths must match the input streams")
        rows = x.numel() // h
        pair = down.new_empty((rows, h * 2))
        _gate_features[(rows,)](
            x, message, pair, None, None, eps, h, next_power_of_2(h), num_warps=2
        )
        z = pair @ down.T
        del pair
        gates = torch.mm(z, weights.T, out_dtype=torch.float32)
        out = norm.new_empty(x.shape)
        _gate_mix[(rows,)](
            x, message, gates, norm, out, None, None, None, eps, h, 512, num_warps=4
        )
        # Save the narrow BF16 latent. The two FP32 gates are cheap to rebuild.
        ctx.save_for_backward(x, message, down, weights, norm, z)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(
        ctx: _GateContext, grad: Tensor
    ) -> tuple[Tensor, Tensor, None, None, None, None]:
        x, message, down, weights, norm, z = ctx.saved_tensors
        h = x.size(-1)
        rows = x.numel() // h
        gates = torch.mm(z, weights.T, out_dtype=torch.float32)
        dg = torch.empty_like(gates)
        dx, dm = torch.empty_like(x), torch.empty_like(message)
        _gate_mix[(rows,)](
            x,
            message,
            gates,
            norm,
            grad.contiguous(),
            dg,
            dx,
            dm,
            ctx.eps,
            h,
            512,
            num_warps=4,
        )
        del gates
        # Preserve FP32 through the gate projection adjoint. Only the
        # down-projection's latent and feature gradients are BF16.
        dz = torch.empty_like(z)
        _latent_grad[(triton.cdiv(rows, 32), triton.cdiv(z.size(1), 32))](
            dg, weights, dz, rows, 2 * h, z.size(1), 32, 32, 32
        )
        del dg
        dpair = dz @ down
        _gate_features[(rows,)](
            x, message, dpair, dx, dm, ctx.eps, h, next_power_of_2(h), num_warps=2
        )
        return dx, dm, None, None, None, None
