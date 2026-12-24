"""Gated activations and adjoints for native block-scaled expert GEMMs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from ...layers.moe_config import MoEActivation
from ..autograd import Function, FunctionCtx


@triton.jit
def _tanh(x: tl.tensor) -> tl.tensor:
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gate_terms(
    g: tl.tensor, u: tl.tensor, ACTIVATION: tl.constexpr, BACKWARD: tl.constexpr
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    dg, du = 1.0, 1.0
    if ACTIVATION == "softcapped_swiglu":
        if BACKWARD:
            # The adjoint subtracts tanh² from one. Preserve the residual
            # derivative close to saturation with full-accuracy FP32 tanh.
            gate_tanh = libdevice.tanh(g * 0.25)
            up_tanh = libdevice.tanh(u * 0.04)
        else:
            gate_tanh = _tanh(g * 0.25)
            up_tanh = _tanh(u * 0.04)
        sigmoid = tl.sigmoid(g)
        gate = 4.0 * gate_tanh * sigmoid
        up = 25.0 * up_tanh
        if BACKWARD:
            # Fix which product contracts so standalone and fused replay
            # agree even when the result lies on a BF16 rounding boundary.
            slope = tl.fma(-gate_tanh, gate_tanh, 1.0)
            dg = tl.fma(slope, sigmoid, gate * (1.0 - sigmoid))
            du = 1.0 - up_tanh * up_tanh
    elif ACTIVATION == "clamped_swiglu":
        clipped = tl.minimum(g, 10.0)
        sigmoid = tl.sigmoid(clipped)
        gate = clipped * sigmoid
        up = tl.maximum(-10.0, tl.minimum(10.0, u))
        if BACKWARD:
            dg = tl.where(g <= 10.0, sigmoid + gate * (1.0 - sigmoid), 0.0)
            du = tl.where(tl.abs(u) <= 10.0, 1.0, 0.0)
    elif ACTIVATION == "clipped_swiglu":
        clipped = tl.minimum(g, 7.0)
        sigmoid = tl.sigmoid(1.702 * clipped)
        gate = clipped * sigmoid
        up = tl.maximum(-7.0, tl.minimum(7.0, u)) + 1.0
        if BACKWARD:
            # Scalar torch.clamp has zero gradient at the limits.
            dg = tl.where(g < 7.0, sigmoid + 1.702 * gate * (1.0 - sigmoid), 0.0)
            du = tl.where(tl.abs(u) < 7.0, 1.0, 0.0)
    else:
        if ACTIVATION == "sampler_swiglu":
            sigmoid = tl.inline_asm_elementwise(
                """ex2.approx.ftz.f32 $0, $1;
                   add.rn.f32 $0, $0, 0f3f800000;
                   rcp.approx.ftz.f32 $0, $0;""",
                constraints="=f,f",
                args=[g * -1.4426950408889634],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            sigmoid = tl.sigmoid(g)
        gate = g * sigmoid
        up = u
        if BACKWARD:
            dg = sigmoid + gate * (1.0 - sigmoid)
            du = 1.0
    return gate, up, dg, du


@triton.jit
def _decode_blocks(codes: tl.tensor, exponent: tl.tensor) -> tl.tensor:
    # E8M0 code zero denotes 2^-127, a subnormal value in FP32.
    scale = tl.where(exponent == 0, 1 << 22, exponent << 23).to(
        tl.float32, bitcast=True
    )
    return codes * tl.expand_dims(scale, -1)


@triton.jit
def _swiglu(
    P: tl.tensor,
    DG: tl.tensor,
    DU: tl.tensor,
    DY: tl.tensor,
    OUT: tl.tensor,
    GD: tl.tensor,
    UD: tl.tensor,
    size: tl.tensor,
    ACTIVATION: tl.constexpr,
    BACKWARD: tl.constexpr,
    RESIDUAL: tl.constexpr,
    TILE: tl.constexpr,
    Scales: tl.tensor = None,
    Replay: tl.tensor = None,
    DY_LORA: tl.tensor = None,
) -> None:
    idx = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    # Load/store gate and up as neighboring BF16 lanes in one transaction.
    pair = tl.program_id(0).to(tl.int64) * (2 * TILE) + tl.arange(0, 2 * TILE)
    pair_valid = (pair // 2) < size
    values = tl.load(P + pair, pair_valid, 0.0).to(tl.float32)
    if Scales is not None:
        block = tl.program_id(0).to(tl.int64) * (TILE // 16) + tl.arange(0, TILE // 16)
        exponent = tl.load(Scales + block, block < size // 16, 0).to(tl.int32)
        values = _decode_blocks(values.reshape(TILE // 16, 32), exponent)
    g, u = tl.split(values.reshape(TILE, 2))
    if RESIDUAL:
        # Preserve the BF16 projection/add boundaries used in the reference.
        g = (
            (g + tl.load(DG + idx, idx < size, 0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        u = (
            (u + tl.load(DU + idx, idx < size, 0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    gate, up, dg, du = _gate_terms(g, u, ACTIVATION, BACKWARD)
    if BACKWARD:
        dy = tl.load(DY + idx, idx < size, 0).to(tl.float32)
        if DY_LORA is not None:
            dy = (
                (dy + tl.load(DY_LORA + idx, idx < size, 0).to(tl.float32))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        dgate = dy * up * dg
        dup = dy * gate * du
        tl.store(OUT + pair, tl.join(dgate, dup).reshape(2 * TILE), pair_valid)
        if GD is not None:
            tl.store(GD + idx, dgate, idx < size)
            tl.store(UD + idx, dup, idx < size)
        if Replay is not None:
            if ACTIVATION == "softcapped_swiglu":
                gate, up, _, _ = _gate_terms(g, u, ACTIVATION, False)
            tl.store(Replay + idx, gate * up, idx < size)
    else:
        tl.store(OUT + idx, gate * up, idx < size)


class _GatedActivationCtx(FunctionCtx[Tensor, Tensor | None, Tensor | None]):
    activation: str | MoEActivation


class _GatedActivation(Function):
    @staticmethod
    def forward(
        ctx: _GatedActivationCtx,
        pre: Tensor,
        gate_delta: Tensor | None,
        up_delta: Tensor | None,
        activation: str | MoEActivation,
    ) -> Tensor:
        ctx.activation = activation
        ctx.save_for_backward(pre, gate_delta, up_delta)
        m, width = pre.shape
        out = pre.new_empty((m, width // 2))
        with torch.cuda.device(pre.device):
            _swiglu[(triton.cdiv(out.numel(), 512),)](
                pre,
                gate_delta,
                up_delta,
                None,
                out,
                None,
                None,
                out.numel(),
                activation,
                False,
                gate_delta is not None,
                512,
            )
        return out

    @staticmethod
    def backward(
        ctx: _GatedActivationCtx, grad: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor | None, None]:
        pre, gate_delta, up_delta = ctx.saved_tensors
        out = torch.empty_like(pre)
        gd = torch.empty_like(gate_delta) if gate_delta is not None else None
        ud = torch.empty_like(up_delta) if up_delta is not None else None
        with torch.cuda.device(pre.device):
            _swiglu[(triton.cdiv(grad.numel(), 512),)](
                pre,
                gate_delta,
                up_delta,
                grad.contiguous(),
                out,
                gd,
                ud,
                grad.numel(),
                ctx.activation,
                True,
                gate_delta is not None,
                512,
            )
        return out, gd, ud, None


class _GatedNVFP4(Function):
    @staticmethod
    def forward(
        ctx: _GatedActivationCtx,
        pre: Tensor,
        gate: Tensor,
        up: Tensor,
        activation: str,
        cu: Tensor,
        expert_scales: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        from ..blockscaled_cast import cast_nvfp4_rows

        ctx.activation = activation
        ctx.save_for_backward(pre, gate, up)
        act = torch.empty_like(gate)
        packed = cast_nvfp4_rows(
            act, cu, expert_scales, gated=(pre, gate, up, activation)
        )
        ctx.mark_non_differentiable(*packed)
        ctx.set_materialize_grads(False)
        return act, *packed

    @staticmethod
    def backward(
        ctx: _GatedActivationCtx,
        grad: Tensor,
        *packed_grads: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
        dpre, dg, du, _ = _GatedActivation.backward(ctx, grad)
        assert dg is not None and du is not None
        return dpre, dg, du, None, None, None


def gated_activation(
    pre: Tensor,
    gate_delta: Tensor | None = None,
    up_delta: Tensor | None = None,
    *,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
) -> Tensor:
    """Interleaved BF16 gate/up projection with optional per-projection LoRA residuals."""
    if (
        pre.ndim != 2
        or pre.size(1) % 2
        or not pre.is_cuda
        or pre.dtype != torch.bfloat16
    ):
        raise ValueError("expected a CUDA BF16 [rows, 2*intermediate] projection")
    if (gate_delta is None) != (up_delta is None):
        raise ValueError("gate and up LoRA residuals must be supplied together")
    if gate_delta is not None and up_delta is not None:
        shape = (pre.size(0), pre.size(1) // 2)
        if any(
            t.shape != shape or t.dtype != pre.dtype or t.device != pre.device
            for t in (gate_delta, up_delta)
        ):
            raise ValueError("gate/up residuals must match the BF16 projection halves")
        gate_delta, up_delta = gate_delta.contiguous(), up_delta.contiguous()
    return _GatedActivation.apply(
        pre.contiguous(), gate_delta, up_delta, MoEActivation(activation).value
    )
