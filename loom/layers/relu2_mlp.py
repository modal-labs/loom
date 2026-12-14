"""Dense squared-ReLU MLP with optional preactivation compression."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..numerics import DType
from .linear import _project, project_lora_a, single_bf16_adapter


def saved_preactivation(pre: Tensor, requested: DType | None) -> DType:
    """Pick the ReLU² kernel's save: one byte per value where MXFP8 applies."""
    # E8M0 scales cover 32 values, and the E4M3 store needs SM90.
    if (
        requested == DType.MXFP8
        and pre.size(1) % 32 == 0
        and torch.cuda.get_device_capability(pre.device)[0] >= 9
    ):
        return DType.MXFP8
    return DType.BF16


def relu2_mlp(
    x: Tensor,
    up: nn.Module,
    down: nn.Module,
    *,
    save_preactivation: DType | None = DType.BF16,
) -> Tensor:
    """Apply two projections around a fused relu(x)².

    On the frozen path, accumulate each adapter's B GEMM into its base result.
    Backward rebuilds the activation from the saved projection, so the down
    adapter keeps only its rank-wide input.
    """
    if save_preactivation not in (DType.MXFP8, DType.BF16, None):
        raise ValueError("saved preactivations require BF16 or MXFP8")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.numel()
        or torch.is_autocast_enabled("cuda")
    ):
        return down(up(x).relu().square())

    from ..kernels.relu2_mlp import relu2

    rows = x.reshape(-1, x.size(-1))
    factors = single_bf16_adapter(up)
    if factors is None:
        pre = up(x).reshape(rows.size(0), -1)
    else:
        weight, a, b = factors
        pre = _project(rows, weight).addmm_(project_lora_a(rows, a), b.T)
    if pre.dtype != x.dtype:
        return down(pre.relu().square().view(*x.shape[:-1], -1))
    save = saved_preactivation(pre, save_preactivation)
    factors = single_bf16_adapter(down)
    act, low = relu2(pre, save, down_a=factors[1] if factors else None)
    del pre
    if factors is None or low is None:
        return down(act.view(*x.shape[:-1], -1))
    weight, _, b = factors
    return _project(act, weight).addmm_(low, b.T).view(*x.shape[:-1], -1)
