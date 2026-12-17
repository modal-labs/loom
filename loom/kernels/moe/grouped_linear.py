"""Expert-sorted linear projections and their weight and input gradients."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ...tracing import adapter_range
from ..autograd import Function, FunctionCtx


def split_mm(rows: Tensor, bank: Tensor, *, offs: Tensor) -> Tensor:
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([part @ matrix for part, matrix in zip(parts, bank, strict=True)])


@dataclass(frozen=True, slots=True)
class FactorGroups:
    """Expert-major spans. A variable bank repeats the slot ranks per expert."""

    cu: Tensor
    ranks: Tensor | None = None
    use_cute: bool = True

    def project(self, x: Tensor, bank: Tensor, *, expand: bool) -> Tensor:
        if self.ranks is not None:
            from .lora_gemm import project

            return project(x, bank, self.cu, self.ranks, expand=expand)
        if self.use_cute:
            from ..quack import gemm

            return gemm(x, bank.mT, cu_seqlens_m=self.cu, tuned=False)
        return F.grouped_mm(x, bank.mT, offs=self.cu[1:])

    def weight_grad(self, grad: Tensor, x: Tensor, *, expand: bool) -> Tensor:
        if self.ranks is not None:
            from .lora_gemm import weight_grad

            return weight_grad(grad, x, self.cu, self.ranks, expand=expand)
        if self.use_cute:
            from ..quack import gemm

            return gemm(grad.T, x, cu_seqlens_k=self.cu, tuned=False)
        return F.grouped_mm(grad.T, x, offs=self.cu[1:])

    def linear(self, x: Tensor, bank: Tensor, *, expand: bool = True) -> Tensor:
        return _GroupedLinear.apply(x.contiguous(), bank.contiguous(), self, expand)


class _GroupedCtx(FunctionCtx[Tensor | None, Tensor]):
    groups: FactorGroups
    expand: bool


class _GroupedLinear(Function):
    @staticmethod
    def forward(
        ctx: _GroupedCtx, x: Tensor, weights: Tensor, groups: FactorGroups, expand: bool
    ) -> Tensor:
        ctx.groups, ctx.expand = groups, expand
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weights)
        return groups.project(x, weights, expand=expand)

    @staticmethod
    def backward(
        ctx: _GroupedCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        x, weights = ctx.saved_tensors
        grad = grad.contiguous()
        with adapter_range("expert_grouped_backward"):
            dx = (
                ctx.groups.project(grad, weights.mT, expand=not ctx.expand)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = (
                ctx.groups.weight_grad(grad, x, expand=ctx.expand)
                if x is not None
                else None
            )
            if dw is not None and dw.size(0) != weights.size(0):
                # Shared down-B. Reduce the expert partials in the same order
                # even when only a single slot is active.
                dw = dw.view(-1, *weights.shape).sum(0)
        return dx, dw, None, None


def grouped_linear(
    x: Tensor,
    weights: Tensor,
    ends: Tensor,
    *,
    use_cute: bool = False,
    ranks: Tensor | None = None,
    expand: bool = True,
) -> Tensor:
    """Apply [expert, out, in] to sorted rows; never gather a matrix per row."""
    w = weights.to(x.dtype)
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        # Grouped BF16 GEMMs require 16-byte aligned strides. Pad odd ranks
        # inside the operation; the registered parameters retain their real rank.
        outputs = w.size(1)
        pad_in, pad_out = (-w.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_in, 0, pad_out))
        if pad_in:
            x = F.pad(x, (0, pad_in))
        groups = FactorGroups(
            F.pad(ends, (1, 0)),
            ranks,
            use_cute and torch.cuda.get_device_capability(x.device)[0] == 10,
        )
        return groups.linear(x, w, expand=expand)[:, :outputs]
    if ranks is not None and ends.numel() != w.size(0):
        w = w.repeat(ends.numel() // w.size(0), 1, 1)
    return split_mm(x, w.transpose(1, 2), offs=ends)
