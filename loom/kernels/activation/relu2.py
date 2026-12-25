"""Squared ReLU with an optional tanh clamp for non-gated feed-forward layers."""

from __future__ import annotations

from functools import partial

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from ...numerics import DType
from ..autograd import Function, FunctionCtx
from ..grouped_linear import grouped_mm, grouped_weight_gradient
from ..lora import weight_gradient
from .gated import _decode_blocks
from .gated_mxfp8_backward import _save_preact_mxfp8


@triton.jit
def _relu2(
    X: tl.tensor,
    Y: tl.tensor,
    Values: tl.tensor,
    Scales: tl.tensor,
    Grad: tl.tensor,
    Delta: tl.tensor,
    Replay: tl.tensor,
    size: tl.tensor,
    ROUND_CLAMP: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    i = base + tl.arange(0, TILE)
    valid = i < size
    x = tl.load(X + i, valid, 0.0)
    # Round the up adapter sum to BF16 before both the clamp and the save.
    if Grad is None and Delta is not None:
        x += tl.load(Delta + i, valid, 0.0)
        if Scales is None:
            tl.store(Values + i, x, valid)
    x = x.to(tl.float32)
    if Scales is not None:
        if Grad is None:
            a, b = tl.split(x.reshape(TILE // 2, 2))
            _save_preact_mxfp8(Values, Scales, a, b, base // 2, size // 2, TILE // 2)
        else:
            block = base // 32 + tl.arange(0, TILE // 32)
            exponent = tl.load(Scales + block, block < size // 32, 0).to(tl.int32)
            x = _decode_blocks(x.reshape(TILE // 32, 32), exponent).reshape(TILE)
    if ROUND_CLAMP is not None:
        t = libdevice.tanh(x * (1.0 / 16.0))
        x = t * 16.0
    clamped = tl.maximum(0.0, x, tl.PropagateNan.ALL)
    if ROUND_CLAMP:
        clamped = clamped.to(tl.bfloat16).to(tl.float32)
    if Grad is None:
        tl.store(Y + i, clamped * clamped, valid)
    else:
        dy = tl.load(Grad + i, valid, 0)
        if Delta is not None:
            dy += tl.load(Delta + i, valid, 0)
        dx = dy.to(tl.float32) * (2.0 * clamped)
        if ROUND_CLAMP is not None:
            dx *= 1.0 - t * t
        tl.store(Y + i, dx, valid)
        if Replay is not None:
            tl.store(Replay + i, clamped * clamped, valid)


class _Context(FunctionCtx[Tensor, Tensor | None, Tensor | None, Tensor | None]):
    round_clamp: bool | None


class _ReLU2(Function):
    """Replay the activation for the down adapter from one saved projection."""

    @staticmethod
    def forward(
        ctx: _Context,
        x: Tensor,
        round_clamp: bool | None,
        save: DType | None,
        down_a: Tensor | None,
        ends: Tensor | None,
        up: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        ctx.round_clamp = round_clamp
        saved, scales = x, None
        if save == DType.MXFP8:
            if x.size(1) % 32:
                raise ValueError("MXFP8 activation saves require width divisible by 32")
            saved = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            scales = x.new_empty((x.size(0), x.size(1) // 32), dtype=torch.uint8)
        elif up is not None:
            saved = torch.empty_like(x)
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            tile = 2048 if scales is not None else 1024
            _relu2[(triton.cdiv(x.numel(), tile),)](
                x,
                y,
                saved,
                scales,
                None,
                up,
                None,
                x.numel(),
                round_clamp,
                tile,
                num_warps=2 if scales is not None else 4,
            )
        ctx.save_for_backward(saved, scales, down_a, ends)
        low = None
        if down_a is not None:
            low = grouped_mm(y, down_a.mT, ends) if ends is not None else y @ down_a.T
        return y, low

    @staticmethod
    def backward(
        ctx: _Context, dy: Tensor, dlow: Tensor | None
    ) -> tuple[Tensor, None, None, Tensor | None, None, Tensor | None]:
        saved, scales, down_a, ends = ctx.saved_tensors
        delta = replay = da = None
        if dlow is not None:
            assert down_a is not None
            dlow = dlow.contiguous()
            delta = (
                grouped_mm(dlow, down_a, ends) if ends is not None else dlow @ down_a
            )
            if ctx.needs_input_grad[3]:
                replay = torch.empty_like(delta)
        dx = torch.empty_like(saved, dtype=dy.dtype)
        with torch.cuda.device(dy.device):
            _relu2[(triton.cdiv(dy.numel(), 1024),)](
                saved,
                dx,
                None,
                scales,
                dy.contiguous(),
                delta,
                replay,
                dy.numel(),
                ctx.round_clamp,
                1024,
            )
        if replay is not None:
            assert dlow is not None
            da = (
                grouped_weight_gradient(dlow, replay, ends)
                if ends is not None
                else weight_gradient(dlow, replay)
            )
        return dx, None, None, da, None, dx if ctx.needs_input_grad[5] else None


def relu2(
    x: Tensor,
    save: DType | None,
    *,
    round_clamp: bool | None = None,
    down_a: Tensor | None = None,
    ends: Tensor | None = None,
    up: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Skip the clamp for None, or apply it with optional projection rounding."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.numel():
        if up is not None:
            x = x + up
        clamped = x if round_clamp is None else 16 * torch.tanh(x.float() / 16)
        if round_clamp:
            clamped = clamped.to(x.dtype)
        y = clamped.relu().square().to(x.dtype)
        low = None
        if down_a is not None:
            from ..grouped_linear import grouped_linear

            low = grouped_linear(y, down_a, ends) if ends is not None else y @ down_a.T
        return y, low
    if up is not None:
        if up.shape != x.shape or up.device != x.device or up.dtype != x.dtype:
            raise ValueError("up residual must match the projection")
        up = up.contiguous()
    return _ReLU2.apply(x.contiguous(), round_clamp, save, down_a, ends, up)


clamped_relu2 = partial(relu2, round_clamp=True)
