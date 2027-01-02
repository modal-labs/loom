"""Expert-sorted linear projections and their weight and input gradients."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..hardware import training_gpu_family
from ..tracing import adapter_range
from .autograd import Function, FunctionCtx
from .lora import NormReplay, lora_linear, weight_gradient


def split_mm(rows: Tensor, bank: Tensor, *, offs: Tensor) -> Tensor:
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([part @ matrix for part, matrix in zip(parts, bank, strict=True)])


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
                x, weights.mT, c=residual, cu_seqlens_m=F.pad(ends, (1, 0)), tuned=False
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


class _FactorCtx(FunctionCtx[Tensor, Tensor, Tensor | None, Tensor | None]):
    normalize: Callable[[Tensor], Tensor] | None


class FactorProjection(Function):
    """Project expert or shared adapter factors, with independent dW row boundaries."""

    @staticmethod
    def forward(
        ctx: _FactorCtx,
        x: Tensor,
        bank: Tensor,
        cu: Tensor | None,
        reduction: Tensor | None = None,
        replay: NormReplay | None = None,
    ) -> Tensor:
        from .quack import gemm

        if bank.ndim == 4:
            # [experts, adapters, hidden, rank] with a zero expert stride.
            bank = bank[0].to(x.dtype).expand_as(bank)
        saved, ctx.normalize = (x, None) if replay is None else replay
        ctx.save_for_backward(saved, bank, cu, reduction)
        if cu is None:
            return F.linear(x, bank)
        return gemm(x, _factor_bank(bank).mT, cu_seqlens_m=cu, tuned=False)

    @staticmethod
    def backward(
        ctx: _FactorCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        x, bank, cu, reduction = ctx.saved_tensors
        if ctx.normalize is not None:
            x = ctx.normalize(x).flatten(0, -2)
        dx, dw = factor_gradients(
            grad,
            x,
            bank,
            cu,
            reduction=reduction,
            input_grad=ctx.needs_input_grad[0],
            weight_grad=ctx.needs_input_grad[1],
        )
        return dx, dw.view_as(bank) if dw is not None else None, None, None, None


def factor_gradients(
    grad: Tensor,
    x: Tensor,
    bank: Tensor,
    cu: Tensor | None,
    *,
    input_grad: bool,
    weight_grad: bool,
    reduction: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    from .quack import adapter_weight_gradient, gemm

    grad = grad.contiguous()
    dx = dw = None
    if input_grad:
        dx = (
            grad @ bank
            if cu is None
            else gemm(grad, _factor_bank(bank), cu_seqlens_m=cu, tuned=False)
        )
    if weight_grad:
        if reduction is not None:
            dw = adapter_weight_gradient(grad, x, reduction)
        else:
            dw = gemm(grad.T, x, cu_seqlens_k=cu, tuned=False)
    return dx, dw


def _use_grouped_mm(x: Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16


def _align_grouped(x: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Pad BF16 GEMM operands to 16-byte strides without changing parameter shapes."""
    pad_in, pad_out = -weights.size(-1) % 8, -weights.size(-2) % 8
    if pad_in or pad_out:
        weights = F.pad(weights, (0, pad_in, 0, pad_out))
    if pad_in:
        x = F.pad(x, (0, pad_in))
    return x, weights


def shared_adapter_linear(
    x: Tensor,
    weights: Tensor,
    cu: Tensor | None,
    *,
    live: Tensor | None = None,
    replay: NormReplay | None = None,
) -> Tensor:
    """Apply shared adapter factors to source tokens or expert-sorted routes."""
    if weights.ndim == 2:
        weights = weights.to(x.dtype)
        if (
            not _use_grouped_mm(x)
            or torch.is_autocast_enabled("cuda")
            or not x.size(0)
            or training_gpu_family(x.device) is None
        ):
            return lora_linear(x, weights, replay=replay)
        cu = None
    else:
        assert cu is not None
        if not x.size(0):
            return F.linear(x, weights[0].to(x.dtype))
        experts = (cu.numel() - 1) // weights.size(0)
        if not _use_grouped_mm(x):
            bank = weights.expand(experts, *weights.shape).flatten(0, 1)
            return split_mm(x, bank.to(x.dtype).mT, offs=cu[1:])

    # Forward and dX cover the whole bucket. Split-K for dW must see the
    # original group lengths, including empty groups, even on a padded replay.
    if cu is None:
        reduction = (
            torch.arange(
                0, x.size(0) + 1, x.size(0), device=x.device, dtype=torch.int32
            )
            if live is None
            else F.pad(live.int().view(1), (1, 0))
        )
    else:
        reduction = cu if live is None else cu.clamp_max(live)
    outputs, inputs = weights.shape[-2:]
    x, weights = _align_grouped(x, weights)
    if x.size(1) != inputs:
        # Normalization replay reconstructs the unpadded input.
        replay = None
    if cu is not None:
        # ExpandBackward sums the per-expert gradients after the FP32 cast.
        weights = weights.expand(experts, *weights.shape)
    out = FactorProjection.apply(x.contiguous(), weights, cu, reduction, replay)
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
