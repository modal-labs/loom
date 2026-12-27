"""Keep post-LoRA gate/up values and reconstruct SwiGLU for the down adapter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...numerics import DType
from ..activation.gated import _gate_terms, _gated_inputs, _swiglu, gated_activation
from ..activation.gated_mxfp8_backward import _save_preact_mxfp8
from ..autograd import Function, FunctionCtx


@triton.jit
def _swiglu_save_preact(
    Pre: tl.tensor,
    Gate: tl.tensor,
    Up: tl.tensor,
    Mixed: tl.tensor,
    Act: tl.tensor,
    Scales: tl.tensor,
    size: tl.tensor,
    ACTIVATION: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    pair = 2 * base + tl.arange(0, 2 * TILE)
    # Interleaved gate/up can exceed 2**31 elements even when size fits int32.
    valid = pair < 2 * size.to(tl.int64)
    g, u = tl.split(tl.load(Pre + pair, valid, 0).reshape(TILE, 2))
    # Add LoRA in the projection dtype before evaluating SwiGLU in FP32.
    if Gate is not None:
        g = g + tl.load(Gate + idx, idx < size, 0)
        u = u + tl.load(Up + idx, idx < size, 0)
    g, u = g.to(tl.float32), u.to(tl.float32)
    if Scales is None:
        tl.store(Mixed + pair, tl.join(g, u).reshape(2 * TILE), valid)
    else:
        _save_preact_mxfp8(Mixed, Scales, g, u, base, size, TILE)
    gate, up, _, _ = _gate_terms(g, u, ACTIVATION, False)
    tl.store(Act + idx, gate * up, idx < size)


def activate_and_save(
    pre: Tensor,
    gate: Tensor | None,
    up: Tensor | None,
    activation: str,
    dtype: DType,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Keep the projection dtype for SwiGLU. Compress only the backward state."""
    act = pre.new_empty((pre.size(0), pre.size(1) // 2))
    if dtype == DType.MXFP8:
        if pre.size(1) % 32:
            raise ValueError("MXFP8 activation saves require width divisible by 32")
        mixed = torch.empty_like(pre, dtype=torch.float8_e4m3fn)
        scales = pre.new_empty((pre.size(0), pre.size(1) // 32), dtype=torch.uint8)
    else:
        mixed, scales = torch.empty_like(pre, dtype=torch.bfloat16), None
    _swiglu_save_preact[(triton.cdiv(act.numel(), 512),)](
        pre,
        gate,
        up,
        mixed,
        act,
        scales,
        act.numel(),
        activation,
        512,
        num_warps=1 if scales is not None else 4,
    )
    return act, mixed, scales


class _ActivationCtx(FunctionCtx[Tensor, Tensor | None, Tensor | None, Tensor | None]):
    activation: str


class _CheckpointedActivation(Function):
    """Own the down-A projection so its weight gradient needn't retain SwiGLU."""

    @staticmethod
    def forward(
        ctx: _ActivationCtx,
        pre: Tensor,
        gate: Tensor | None,
        up: Tensor | None,
        activation: str,
        dtype: DType,
        down_a: Tensor | None,
        offsets: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        ctx.activation = activation
        act, saved, scales = activate_and_save(pre, gate, up, activation, dtype)
        ctx.save_for_backward(saved, scales, down_a, offsets)
        low = None
        if down_a is not None:
            from ..quack import gemm

            assert offsets is not None
            low = gemm(act, down_a.mT, cu_seqlens_m=offsets, tuned=False)
        return act, low

    @staticmethod
    def backward(
        ctx: _ActivationCtx, grad: Tensor, dlow: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        saved, scales, down_a, offsets = ctx.saved_tensors
        dr = replay = dda = None
        if dlow is not None:
            from ..quack import gemm

            assert down_a is not None and offsets is not None
            dlow = dlow.contiguous()
            dr = gemm(dlow, down_a, cu_seqlens_m=offsets, tuned=False)
            if ctx.needs_input_grad[5]:
                replay = torch.empty_like(dr)
        dpre = torch.empty_like(saved, dtype=grad.dtype)
        dg = du = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dg, du = dpre.new_empty(grad.shape), dpre.new_empty(grad.shape)
        with torch.cuda.device(saved.device):
            _swiglu[(triton.cdiv(grad.numel(), 512),)](
                saved,
                None,
                None,
                grad.contiguous(),
                dpre,
                dg,
                du,
                grad.numel(),
                ctx.activation,
                True,
                False,
                512,
                scales,
                replay,
                dr,
            )
        if replay is not None:
            assert dlow is not None and offsets is not None
            dda = gemm(dlow.T, replay, cu_seqlens_k=offsets, tuned=False)
        return dpre, dg, du, None, None, dda, None


def expert_activation(
    pre: Tensor,
    activation: str,
    save_preactivation: DType | None,
    *,
    deltas: tuple[Tensor | None, Tensor] | None = None,
    down_a: Tensor | None = None,
    ends: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Apply the pointwise expert activation and optionally checkpoint down-A."""
    gate, up = deltas or (None, None)
    squared = activation in ("relu2", "clamped_relu2")
    if not squared and save_preactivation is None:
        return gated_activation(pre, gate, up, activation=activation), None
    # Only BF16 has a grouped down-A kernel. Other compute dtypes use the
    # caller's ordinary adapter projection on the returned activation.
    if pre.dtype != torch.bfloat16:
        down_a = None
    rank = 0
    if down_a is not None:
        if ends is None:
            raise ValueError("a down adapter requires expert offsets")
        rank = down_a.size(1)
        down_a = down_a.to(pre.dtype).contiguous()
        if rank % 8:
            down_a = F.pad(down_a, (0, 0, 0, -rank % 8))
    if squared:
        from ..activation.relu2 import ReLU2Mode, relu2

        mode = ReLU2Mode.PLAIN if activation == "relu2" else ReLU2Mode.TANH_ROUND
        act, low = relu2(
            pre, save_preactivation, mode=mode, down_a=down_a, ends=ends, up=up
        )
    else:
        if save_preactivation not in (DType.MXFP8, DType.BF16):
            raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
        offsets = (
            F.pad(ends, (1, 0)) if ends is not None and down_a is not None else None
        )
        inputs = _gated_inputs(pre, gate, up)
        with torch.cuda.device(pre.device):
            act, low = _CheckpointedActivation.apply(
                *inputs, activation, save_preactivation, down_a, offsets
            )
    return act, low[:, :rank] if low is not None else None
