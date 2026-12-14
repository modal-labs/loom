"""Squared ReLU between two projections, saving one rectified preactivation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..numerics import DType
from .autograd import Function, FunctionCtx
from .moe.activation import decode_blocks
from .moe.gated_mxfp8_backward import save_preact_mxfp8
from .moe.recompute import adapter_mm


@triton.jit
def _relu2(
    Pre: tl.tensor,
    Act: tl.tensor,
    Values: tl.tensor,
    Scales: tl.tensor,
    size: tl.tensor,
    pairs: tl.tensor,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    r = tl.maximum(tl.load(Pre + idx, idx < size, 0).to(tl.float32), 0.0)
    if Scales is not None:
        # Neighbors share the two-lane encoder used for gate/up saves, which
        # keeps each 32-value block in plain row order.
        a, b = tl.split(r.reshape(TILE // 2, 2))
        save_preact_mxfp8(Values, Scales, a, b, base // 2, pairs, TILE // 2)
    tl.store(Act + idx, r * r, idx < size)


@triton.jit
def _relu2_backward(
    Saved: tl.tensor,
    Scales: tl.tensor,
    Grad: tl.tensor,
    GradLoRA: tl.tensor,
    DPre: tl.tensor,
    Replay: tl.tensor,
    size: tl.tensor,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    valid = idx < size
    r = tl.load(Saved + idx, valid, 0.0).to(tl.float32)
    if Scales is not None:
        block = base // 32 + tl.arange(0, TILE // 32)
        exponent = tl.load(Scales + block, block < size // 32, 0).to(tl.int32)
        r = decode_blocks(r.reshape(TILE // 32, 32), exponent).reshape(TILE)
    else:
        r = tl.maximum(r, 0.0)
    dy = tl.load(Grad + idx, valid, 0)
    if GradLoRA is not None:
        dy += tl.load(GradLoRA + idx, valid, 0)
    tl.store(DPre + idx, 2.0 * r * dy.to(tl.float32), valid)
    if Replay is not None:
        tl.store(Replay + idx, r * r, valid)


class _ReLU2Context(FunctionCtx[Tensor, Tensor | None, Tensor | None, Tensor | None]):
    use_cute: bool


class ReLU2(Function):
    """Include the down adapter's A projection so only its narrow output survives.

    BF16 saves keep the projection itself. MXFP8 saves keep its rectified value
    at one byte per element, which is all either adjoint needs.
    """

    @staticmethod
    def forward(
        ctx: _ReLU2Context,
        pre: Tensor,
        down_a: Tensor | None,
        offsets: Tensor | None,
        save: DType,
        use_cute: bool,
    ) -> tuple[Tensor, Tensor | None]:
        rows, width = pre.shape
        ctx.use_cute = use_cute
        values = scales = None
        if save == DType.MXFP8:
            if width % 32:
                raise ValueError("MXFP8 saves require a width divisible by 32")
            values = pre.new_empty((rows, width), dtype=torch.float8_e4m3fn)
            scales = pre.new_empty((rows, width // 32), dtype=torch.uint8)
        ctx.save_for_backward(
            pre if values is None else values, scales, down_a, offsets
        )
        act = torch.empty_like(pre)
        with torch.cuda.device(pre.device):
            _relu2[(triton.cdiv(act.numel(), 512),)](
                pre,
                act,
                values,
                scales,
                act.numel(),
                act.numel() // 2,
                512,
                num_warps=1 if scales is not None else 4,
            )
        low = None
        if down_a is not None:
            low = (
                act @ down_a.T
                if offsets is None
                else adapter_mm(act, down_a.mT, offsets, use_cute)
            )
        return act, low

    @staticmethod
    def backward(
        ctx: _ReLU2Context, grad: Tensor, dlow: Tensor | None
    ) -> tuple[Tensor, Tensor | None, None, None, None]:
        saved, scales, down_a, offsets = ctx.saved_tensors
        grad = grad.contiguous()
        delta = replay = da = None
        if dlow is not None and down_a is not None:
            dlow = dlow.contiguous()
            delta = (
                dlow @ down_a
                if offsets is None
                else adapter_mm(dlow, down_a, offsets, ctx.use_cute)
            )
            if ctx.needs_input_grad[1]:
                replay = torch.empty_like(grad)
        dpre = torch.empty_like(grad)
        with torch.cuda.device(grad.device):
            _relu2_backward[(triton.cdiv(grad.numel(), 512),)](
                saved, scales, grad, delta, dpre, replay, grad.numel(), 512
            )
        if replay is not None:
            assert dlow is not None
            da = (
                dlow.T @ replay
                if offsets is None
                else adapter_mm(dlow.T, replay, offsets, ctx.use_cute, wgrad=True)
            )
        return dpre, da, None, None, None


def relu2(
    pre: Tensor,
    save: DType,
    *,
    down_a: Tensor | None = None,
    ends: Tensor | None = None,
    use_cute: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Return relu(pre)² and, given a down adapter, its rank-wide A projection.

    Pass sorted group ends with a stacked [groups, rank, width] adapter.
    """
    if save not in (DType.MXFP8, DType.BF16):
        raise ValueError("saved preactivations require BF16 or MXFP8")
    if pre.ndim != 2 or pre.dtype != torch.bfloat16 or not pre.is_cuda:
        raise ValueError("expected CUDA BF16 [rows, width] preactivations")
    offsets = None
    rank = 0
    if down_a is not None:
        if (down_a.ndim == 3) != (ends is not None):
            raise ValueError("a stacked down adapter requires group offsets")
        rank = down_a.size(-2)
        down_a = down_a.to(pre.dtype).contiguous()
        if ends is not None:
            offsets = torch.nn.functional.pad(ends, (1, 0)) if use_cute else ends
            # Grouped BF16 GEMMs need 16-byte aligned operands.
            if rank % 8:
                down_a = torch.nn.functional.pad(down_a, (0, 0, 0, -rank % 8))
    act, low = ReLU2.apply(pre.contiguous(), down_a, offsets, save, use_cute)
    return act, low[:, :rank] if low is not None else None
