"""Dense SwiGLU with optional gate/up preactivation compression."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..numerics import DType
from .linear import (
    BF16Adapters,
    bf16_adapters,
    project_lora_a,
    trainable_bf16_weight,
)
from .moe_config import MoEActivation


def gated_mlp(
    x: Tensor,
    gate: nn.Module,
    up: nn.Module,
    down: nn.Module,
    *,
    activation: MoEActivation = MoEActivation.SWIGLU,
    save_preactivation: DType | None = DType.BF16,
) -> Tensor:
    """Apply three independent dense projections around a fused SwiGLU.

    On the frozen path, accumulate the adapter B GEMM directly into each
    base result. Down-A and trainable down weight gradients use SwiGLU
    replayed from gate/up.
    """
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if activation == MoEActivation.CLIPPED_SWIGLU:
        raise ValueError("Clipped SwiGLU is only supported by the expert kernels")

    def activate(g: Tensor, u: Tensor) -> Tensor:
        if activation == MoEActivation.CLAMPED_SWIGLU:
            return (F.silu(g.float().clamp(max=10)) * u.float().clamp(-10, 10)).to(
                g.dtype
            )
        if activation == MoEActivation.SOFTCAPPED_SWIGLU:
            gate = 4 * torch.tanh(g.float() / 4) * torch.sigmoid(g.float())
            return (gate * (25 * torch.tanh(u.float() / 25))).to(g.dtype)
        return F.silu(g) * u

    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.numel()
        or torch.is_autocast_enabled("cuda")
    ):
        return down(activate(gate(x), up(x)))

    from ..kernels.gated_mlp import SwiGLU

    rows = x.reshape(-1, x.size(-1))

    def project(
        layer: nn.Module, factors: BF16Adapters | None, lows: list[Tensor]
    ) -> Tensor:
        if factors is None:
            return layer(x).reshape(rows.size(0), -1).contiguous()
        return factors.project(rows, tuple(lows) or factors.project_a(rows))

    gate_factors = bf16_adapters(gate, rows.size(0), allow_fp8_block=True)
    up_factors = bf16_adapters(up, rows.size(0), allow_fp8_block=True)
    gate_low, up_low = [], []
    if (
        gate_factors is not None
        and up_factors is not None
        and gate_factors.widths == up_factors.widths
        and all(a.size(0) % 8 == 0 for a in (*gate_factors.a, *up_factors.a))
    ):
        # Share the input read and dX reduction for each adapter.
        for part, ga, ua in zip(
            rows.split(gate_factors.widths), gate_factors.a, up_factors.a, strict=True
        ):
            low = project_lora_a(part, torch.cat((ga, ua)))
            g, u = low.split((ga.size(0), ua.size(0)), dim=-1)
            gate_low.append(g)
            up_low.append(u)
    g = project(gate, gate_factors, gate_low)
    u = project(up, up_factors, up_low)
    if g.shape != u.shape or g.dtype != x.dtype or u.dtype != x.dtype:
        return down(activate(g, u).view(*x.shape[:-1], -1))
    factors = bf16_adapters(down, rows.size(0), allow_fp8_block=True)
    weight = None if factors else trainable_bf16_weight(down)
    act, *lows = SwiGLU.apply(
        g,
        u,
        save_preactivation or DType.BF16,
        activation.value,
        factors.widths if factors else (),
        weight,
        *(factors.a if factors else ()),
    )
    del g, u
    if weight is not None:
        return act.view(*x.shape[:-1], -1)
    if factors is None:
        return down(act.view(*x.shape[:-1], -1))
    return factors.project(act, tuple(lows)).view(*x.shape[:-1], -1)
