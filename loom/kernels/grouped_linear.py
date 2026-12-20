"""Expert-sorted linear projections and their weight and input gradients."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

import torch
from torch import Tensor
from torch.nn import functional as F

from ..tracing import adapter_range
from .autograd import Function, FunctionCtx
from .lora import NormReplay, weight_gradient


def split_mm(rows: Tensor, bank: Tensor, *, offs: Tensor) -> Tensor:
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    # Match grouped_mm's BF16 compute even on CUDA devices using this fallback.
    with (
        torch.autocast("cuda", enabled=False)
        if rows.is_cuda and rows.dtype == torch.bfloat16
        else nullcontext()
    ):
        return torch.cat(
            [part @ matrix for part, matrix in zip(parts, bank, strict=True)]
        )


def grouped_mm(x: Tensor, bank: Tensor, ends: Tensor) -> Tensor:
    """Skip grouped scheduling for a single matrix covering every row."""
    # Unlike matmul, grouped_mm keeps its BF16 operands under FP16 autocast.
    if len(bank) == 1 and not torch.is_autocast_enabled("cuda"):
        return x @ bank[0]
    return F.grouped_mm(x, bank, offs=ends)


def grouped_weight_gradient(grad: Tensor, x: Tensor, ends: Tensor) -> Tensor:
    if ends.numel() == 1 and not torch.is_autocast_enabled("cuda"):
        return weight_gradient(grad, x).unsqueeze(0)
    return F.grouped_mm(grad.T, x, offs=ends)


class _GroupedCtx(FunctionCtx[Tensor | None, Tensor, Tensor]):
    replay: Callable[[Tensor], Tensor] | None


class _GroupedLinear(Function):
    @staticmethod
    def forward(
        ctx: _GroupedCtx,
        x: Tensor,
        weights: Tensor,
        ends: Tensor,
        residual: Tensor | None,
        replay: NormReplay | None,
    ) -> Tensor:
        # Only the weight gradient needs the input. It can share a saved
        # pre-normalization residual with the norm's own backward.
        saved, ctx.replay = (x, None) if replay is None else replay
        ctx.save_for_backward(saved if ctx.needs_input_grad[1] else None, weights, ends)
        if residual is not None:
            from .quack import bf16_residual

            return bf16_residual(
                x, weights.mT, residual, cu_seqlens_m=F.pad(ends, (1, 0)), tuned=False
            )["D"]
        return grouped_mm(x, weights.mT, ends)

    @staticmethod
    def backward(
        ctx: _GroupedCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, Tensor | None, None]:
        # A sliced/interleaved caller can supply a non-GEMM-compatible stride.
        x, weights, ends = ctx.saved_tensors
        grad = grad.contiguous()
        dx = dw = None
        with adapter_range("expert_grouped_backward"):
            if ctx.needs_input_grad[0]:
                dx = grouped_mm(grad, weights, ends)
            if x is not None:
                if ctx.replay is not None:
                    x = ctx.replay(x).flatten(0, -2)
                dw = grouped_weight_gradient(grad, x, ends)
        return dx, dw, None, grad if ctx.needs_input_grad[3] else None, None


def _factor_bank(bank: Tensor) -> Tensor:
    # Materialize the shared down-B only for the grouped GEMM.
    return bank.flatten(0, 1).contiguous() if bank.ndim == 4 else bank


class FactorProjection(Function):
    """Grouped CuTe projection, optionally sharing a bank across experts."""

    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, bank: Tensor, cu: Tensor) -> Tensor:
        from .quack import gemm

        if bank.ndim == 4:
            # [experts, adapters, hidden, rank] with a zero expert stride.
            bank = bank[0].to(x.dtype).expand_as(bank)
        ctx.save_for_backward(x, bank, cu)
        return gemm(x, _factor_bank(bank).mT, cu_seqlens_m=cu, tuned=False)

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        x, bank, cu = ctx.saved_tensors
        dx, dw = factor_gradients(
            grad,
            x,
            bank,
            cu,
            input_grad=ctx.needs_input_grad[0],
            weight_grad=ctx.needs_input_grad[1],
        )
        return dx, dw.view_as(bank) if dw is not None else None, None


def factor_gradients(
    grad: Tensor,
    x: Tensor,
    bank: Tensor,
    cu: Tensor,
    *,
    input_grad: bool,
    weight_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    from .quack import gemm

    grad = grad.contiguous()
    dx = (
        gemm(grad, _factor_bank(bank), cu_seqlens_m=cu, tuned=False)
        if input_grad
        else None
    )
    dw = gemm(grad.T, x, cu_seqlens_k=cu, tuned=False) if weight_grad else None
    return dx, dw


def _use_grouped_mm(x: Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    )


def _align_grouped(x: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Pad BF16 GEMM operands to 16-byte strides without changing parameter shapes."""
    pad_in, pad_out = -weights.size(2) % 8, -weights.size(1) % 8
    if pad_in or pad_out:
        weights = F.pad(weights, (0, pad_in, 0, pad_out))
    if pad_in:
        x = F.pad(x, (0, pad_in))
    return x, weights


def shared_adapter_linear(x: Tensor, weights: Tensor, cu: Tensor) -> Tensor:
    """Apply [adapter, out, in] in (expert, adapter) order, saving one bank."""
    experts = (cu.numel() - 1) // weights.size(0)
    if not _use_grouped_mm(x):
        bank = weights.expand(experts, *weights.shape).flatten(0, 1)
        return split_mm(x, bank.to(x.dtype).mT, offs=cu[1:])
    outputs = weights.size(1)
    x, weights = _align_grouped(x, weights)
    # Keep the expert dimension as a view. ExpandBackward sums the per-expert
    # gradients after the cast back to the original adapter dtype.
    bank = weights.expand(experts, *weights.shape)
    out = FactorProjection.apply(x.contiguous(), bank, cu)
    return out[:, :outputs]


def grouped_linear(
    x: Tensor,
    weights: Tensor,
    ends: Tensor,
    *,
    use_cute: bool = False,
    residual: Tensor | None = None,
    replay: NormReplay | None = None,
) -> Tensor:
    """Apply [expert, out, in] to sorted rows; never gather a matrix per row."""
    w = weights.to(x.dtype)
    if _use_grouped_mm(x):
        outputs = w.size(1)
        x, w = _align_grouped(x, w)
        x, w = x.contiguous(), w.contiguous()
        if use_cute:
            out = FactorProjection.apply(x, w, F.pad(ends, (1, 0)))
        else:
            # Replaying normalization reconstructs the unpadded input.
            if w.size(2) != weights.size(2):
                replay = None
            # Fold the BF16 add into the epilogue without an extra wide buffer.
            if (
                residual is not None
                and residual.dtype == x.dtype
                and w.size(1) == outputs
            ):
                return _GroupedLinear.apply(x, w, ends, residual, replay)
            out = _GroupedLinear.apply(x, w, ends, None, replay)
        out = out[:, :outputs]
    else:
        out = split_mm(x, w.mT, offs=ends)
    return out if residual is None else residual + out
