"""Dense SwiGLU with optional gate/up preactivation compression."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..numerics import DType
from .linear import LoRALinear, _project, project_lora_a


def _adapter(layer: nn.Module) -> tuple[Tensor, Tensor, Tensor] | None:
    """Only bypass a plain, single-adapter forward with the default numerics."""
    hooks = nn.modules.module
    if (
        type(layer) is not LoRALinear
        or layer.num_adapters != 1
        or not layer.rank
        or layer.weight.requires_grad
        or layer.weight.dtype != torch.bfloat16
        or layer.bias is not None
        or layer.compute_dtypes
        or "forward" in vars(layer)
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    ):
        return None
    a, b = layer.active_weights()
    return layer.weight, a.bfloat16(), b.bfloat16()


def gated_mlp(
    x: Tensor,
    gate: nn.Module,
    up: nn.Module,
    down: nn.Module,
    *,
    save_preactivation: DType | None = DType.BF16,
) -> Tensor:
    """Apply three independent dense projections around a fused SwiGLU.

    On the frozen path, accumulate the adapter B GEMM directly into each
    base result. The down-A gradient uses SwiGLU replayed from gate/up.
    """
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.numel()
        or torch.is_autocast_enabled("cuda")
    ):
        return down(F.silu(gate(x)) * up(x))

    from ..kernels.gated_mlp import SwiGLU

    rows = x.reshape(-1, x.size(-1))

    def project(layer: nn.Module) -> Tensor:
        factors = _adapter(layer)
        if factors is None:
            return layer(x).reshape(rows.size(0), -1).contiguous()
        weight, a, b = factors
        low = project_lora_a(rows, a)
        return _project(rows, weight).addmm_(low, b.T)

    g, u = project(gate), project(up)
    if g.shape != u.shape or g.dtype != x.dtype or u.dtype != x.dtype:
        return down((F.silu(g) * u).view(*x.shape[:-1], -1))
    factors = _adapter(down)
    act, low = SwiGLU.apply(
        g, u, factors[1] if factors else None, save_preactivation or DType.BF16
    )
    del g, u
    if factors is None:
        return down(act.view(*x.shape[:-1], -1))
    weight, _, b = factors
    out = _project(act, weight).addmm_(low, b.T)
    return out.view(*x.shape[:-1], -1)
