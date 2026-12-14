"""Dense SwiGLU with optional gate/up preactivation compression."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..numerics import DType
from .linear import _project, project_lora_a, single_bf16_adapter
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
    base result. The down-A gradient uses SwiGLU replayed from gate/up.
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
        layer: nn.Module,
        factors: tuple[Tensor, Tensor, Tensor] | None,
        low: Tensor | None,
    ) -> Tensor:
        if factors is None:
            return layer(x).reshape(rows.size(0), -1).contiguous()
        weight, a, b = factors
        if low is None:
            low = project_lora_a(rows, a)
        return _project(rows, weight).addmm_(low, b.T)

    gate_factors, up_factors = single_bf16_adapter(gate), single_bf16_adapter(up)
    gate_low = up_low = None
    if gate_factors is not None and up_factors is not None:
        # Share the input read and dX reduction. Keep both BF16 slices 16-byte
        # aligned so the B GEMMs can use the same cuBLAS epilogues.
        ga, ua = gate_factors[1], up_factors[1]
        if ga.size(0) % 8 == ua.size(0) % 8 == 0:
            low = project_lora_a(rows, torch.cat((ga, ua)))
            gate_low, up_low = low.split((ga.size(0), ua.size(0)), dim=-1)
    g = project(gate, gate_factors, gate_low)
    u = project(up, up_factors, up_low)
    if g.shape != u.shape or g.dtype != x.dtype or u.dtype != x.dtype:
        return down(activate(g, u).view(*x.shape[:-1], -1))
    factors = single_bf16_adapter(down)
    act, low = SwiGLU.apply(
        g,
        u,
        factors[1] if factors else None,
        save_preactivation or DType.BF16,
        activation.value,
    )
    del g, u
    if factors is None:
        return down(act.view(*x.shape[:-1], -1))
    weight, _, b = factors
    out = _project(act, weight).addmm_(low, b.T)
    return out.view(*x.shape[:-1], -1)
