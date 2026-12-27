"""Per-expert RMSNorm before combining routes in token order.

Only a few models, such as Amazon Ergo, normalize each expert's output
before mixing. Each expert has its own RMSNorm weight vector.

    for i in range(num_rows):
        y[i] = normalize(x[i]) * weight[expert_ids[i]]
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _rms_norm(
    X: tl.tensor,
    Weight: tl.tensor,
    Experts: tl.tensor,
    Grad: tl.tensor,
    Out: tl.tensor,
    eps: float,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Experts + row).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offset = row * H + col
    x = tl.load(X + offset, col < H, 0).to(tl.float32)
    w = tl.load(Weight + expert * H + col, col < H, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    if Grad is None:
        y = (x * inv) * w
    else:
        dy = tl.load(Grad + offset, col < H, 0).to(tl.float32) * w
        dot = tl.sum(x * dy, 0) / H
        y = (dy - x * (dot * inv * inv)) * inv
    tl.store(Out + offset, y, col < H)


def _run(
    x: Tensor, weight: Tensor, experts: Tensor, eps: float, grad: Tensor | None = None
) -> Tensor:
    out = torch.empty_like(x)
    width = x.size(1)
    with torch.cuda.device(x.device):
        _rms_norm[(x.size(0),)](
            x,
            weight,
            experts,
            grad,
            out,
            eps,
            width,
            next_power_of_2(width),
            num_warps=8 if width >= 4096 else 4,
        )
    return out


class _NormCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    eps: float


class FrozenExpertNorm(Function):
    """Recompute the inverse RMS from BF16 rows without expanding the scale bank."""

    @staticmethod
    def forward(
        ctx: _NormCtx, x: Tensor, weight: Tensor, experts: Tensor, eps: float
    ) -> Tensor:
        if not (
            x.is_contiguous() and weight.is_contiguous() and experts.is_contiguous()
        ):
            raise ValueError(
                "expert RMSNorm requires contiguous outputs, weights and expert IDs"
            )
        ctx.save_for_backward(x, weight, experts)
        ctx.eps = eps
        return _run(x, weight, experts, eps)

    @staticmethod
    def backward(ctx: _NormCtx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        x, weight, experts = ctx.saved_tensors
        dx = _run(x, weight, experts, ctx.eps, grad.contiguous())
        return dx, None, None, None
