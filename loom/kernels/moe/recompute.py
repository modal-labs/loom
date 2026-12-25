"""Keep post-LoRA gate/up values and reconstruct SwiGLU for the down adapter."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...numerics import DType
from ..activation.gated import _gate_terms, _swiglu, gated_activation
from ..activation.gated_mxfp8_backward import _save_preact_mxfp8
from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from .cute_mlp import ExpertWeight


def project_down(
    act: Tensor,
    down: ExpertWeight,
    project: Callable[[Tensor, ExpertWeight], Tensor],
    combine: Callable[[Tensor], Tensor] | None,
) -> Tensor:
    """Checkpoint through the router mix so it never pins a wide expert output."""
    if combine is None:
        return project(act, down)

    from torch.utils.checkpoint import checkpoint

    from .weights.blockscaled import NativePeerWeight
    from .weights.mxfp8_training import MXFP8TrainingWeight

    # Replaying from a lossy preactivation changes the router gradient.
    run = partial(checkpoint, use_reentrant=False, preserve_rng_state=False)
    if isinstance(down, NativePeerWeight) and down.reload is not None:
        # Borrow the current FSDP all-gather only for the original forward.
        initial: NativePeerWeight | None = down
        reload = down.reload

        def packed(x: Tensor) -> Tensor:
            bank = initial if initial is not None else reload()
            return combine(project(x, bank))

        y = run(packed, act)
        initial = None
        return y

    # Pass parameters through checkpoint for version checks and saved-tensor hooks.
    if isinstance(down, MXFP8TrainingWeight):
        wrap = partial(
            MXFP8TrainingWeight, grad_key=down.grad_key, replicas=down.replicas
        )
        # Replay uses private rows while the peer buffer carries dY.
        first: MXFP8TrainingWeight | None = down

        def trainable(x: Tensor, w: Tensor) -> Tensor:
            return combine(project(x, first if first is not None else wrap(w)))

        out = run(trainable, act, down.master)
        first = None
        return out
    return run(lambda x, w: combine(project(x, w)), act, down)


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
    relu2 = activation == "clamped_relu2"
    if not relu2 and save_preactivation is None:
        return gated_activation(pre, *(deltas or ()), activation=activation), None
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
    if relu2:
        from ..activation.relu2 import clamped_relu2

        if deltas is not None:
            pre = pre + deltas[1]
        act, low = clamped_relu2(pre, save_preactivation, down_a=down_a, ends=ends)
        return act, low[:, :rank] if low is not None else None
    gate = up = None
    if save_preactivation not in (DType.MXFP8, DType.BF16):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if pre.ndim != 2 or pre.size(1) % 2:
        raise ValueError("expected interleaved [rows, 2 * intermediate] gate/up")
    if deltas is not None:
        gate, up = deltas
        if (
            gate is None
            or gate.shape != up.shape
            or gate.shape != (pre.size(0), pre.size(1) // 2)
        ):
            raise ValueError("gate/up residuals must match the projection halves")
        gate, up = gate.contiguous(), up.contiguous()
    offsets = F.pad(ends, (1, 0)) if ends is not None and down_a is not None else None
    with torch.cuda.device(pre.device):
        act, low = _CheckpointedActivation.apply(
            pre.contiguous(), gate, up, activation, save_preactivation, down_a, offsets
        )
    return act, low[:, :rank] if low is not None else None
