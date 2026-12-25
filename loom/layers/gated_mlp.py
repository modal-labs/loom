"""Dense SwiGLU with optional gate/up preactivation compression."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..flops import FlopBatch, FlopCount
from ..numerics import DType
from .linear import BF16Adapters, bf16_adapters, linear_flops, trainable_bf16_weight
from .moe_config import MoEActivation


def mlp_flops(batch: FlopBatch, width: int, mid: int, input_grad: bool) -> FlopCount:
    rank = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
    up = linear_flops(batch, width, mid, rank=rank, input_grad=input_grad)
    return (
        up
        + up
        + linear_flops(batch, mid, width, rank=rank, input_grad=bool(up.backward))
    )


def gated_mlp(
    x: Tensor,
    gate: nn.Module,
    up: nn.Module,
    down: nn.Module,
    *,
    activation: MoEActivation = MoEActivation.SWIGLU,
    pass_index: int = 0,
    save_preactivation: DType | None = DType.BF16,
) -> Tensor:
    """Apply three independent dense projections around a fused SwiGLU.

    Down-A and trainable down weight gradients use SwiGLU replayed from gate/up.
    """
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if activation == MoEActivation.CLIPPED_SWIGLU:
        raise ValueError("Clipped SwiGLU is only supported by the expert kernels")
    if not MoEActivation(activation).gated:
        raise ValueError("gated_mlp requires a gated activation")

    def activate(g: Tensor, u: Tensor) -> Tensor:
        if activation == MoEActivation.CLAMPED_SWIGLU:
            return (F.silu(g.float().clamp(max=10)) * u.float().clamp(-10, 10)).to(
                g.dtype
            )
        if activation == MoEActivation.SOFTCAPPED_SWIGLU:
            gate = 4 * torch.tanh(g.float() / 4) * torch.sigmoid(g.float())
            return (gate * (25 * torch.tanh(u.float() / 25))).to(g.dtype)
        return F.silu(g) * u

    kwargs = {"pass_index": pass_index} if pass_index else {}
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.numel()
        or torch.is_autocast_enabled("cuda")
    ):
        return down(activate(gate(x, **kwargs), up(x, **kwargs)), **kwargs)

    from ..kernels.activation.dense_swiglu import SwiGLU

    rows = x.reshape(-1, x.size(-1))

    def project(
        layer: nn.Module, factors: BF16Adapters | None, low: Tensor | None
    ) -> Tensor:
        if factors is None:
            return layer(x, **kwargs).reshape(rows.size(0), -1).contiguous()
        return factors.project(
            rows,
            low if low is not None else factors.project_a(rows),
            pass_index=pass_index,
        )

    gate_factors = bf16_adapters(gate, rows.size(0), allow_packed=True)
    up_factors = bf16_adapters(up, rows.size(0), allow_packed=True)
    gate_low = up_low = None
    if gate_factors is not None and up_factors is not None:
        low = gate_factors.project_a(rows, up_factors)
        gate_low, up_low = low.split(
            (gate_factors.a.size(-2), up_factors.a.size(-2)), dim=-1
        )
    g = project(gate, gate_factors, gate_low)
    u = project(up, up_factors, up_low)
    if g.shape != u.shape or g.dtype != x.dtype or u.dtype != x.dtype:
        return down(activate(g, u).view(*x.shape[:-1], -1), **kwargs)
    factors = bf16_adapters(down, rows.size(0), allow_packed=True)
    weight = None if factors else trainable_bf16_weight(down)
    act, *lows = SwiGLU.apply(
        g,
        u,
        save_preactivation or DType.BF16,
        activation.value,
        factors.ends if factors else None,
        weight,
        factors.a if factors else None,
    )
    del g, u
    if weight is not None:
        return act.view(*x.shape[:-1], -1)
    if factors is None:
        return down(act.view(*x.shape[:-1], -1), **kwargs)
    return factors.project(act, lows[0], pass_index=pass_index).view(*x.shape[:-1], -1)
