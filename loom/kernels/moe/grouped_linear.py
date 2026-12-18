"""Expert-sorted linear projections and their weight and input gradients."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ...tracing import adapter_range
from ..autograd import Function, FunctionCtx
from ..lora import NormReplay, weight_gradient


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
            from ..quack import bf16_residual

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


def _use_grouped_mm(x: Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    )


def _adapter_bank(weights: Tensor, cu: Tensor) -> Tensor:
    experts = (cu.numel() - 1) // weights.size(0)
    return weights.repeat(experts, 1, 1)


class _SharedAdapterCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    weight_dtype: torch.dtype


class SharedAdapterLinear(Function):
    """Keep one down-B per adapter for both the input gradient and peer replay."""

    @staticmethod
    def forward(
        ctx: _SharedAdapterCtx, x: Tensor, weights: Tensor, cu: Tensor
    ) -> tuple[Tensor, Tensor]:
        from ..quack import gemm

        # Graph replay overwrites the FP32 staging buffer on the next layer.
        compact = weights.detach().to(x.dtype)
        ctx.weight_dtype = weights.dtype
        ctx.save_for_backward(x, compact, cu)
        ctx.mark_non_differentiable(compact)
        ctx.set_materialize_grads(False)
        y = gemm(x, _adapter_bank(compact, cu).mT, cu_seqlens_m=cu, tuned=False)
        return y, compact

    @staticmethod
    def backward(
        ctx: _SharedAdapterCtx, grad: Tensor, _compact_grad: None
    ) -> tuple[Tensor | None, Tensor | None, None]:
        from .cute_mlp import _factor_gradients

        x, compact, cu = ctx.saved_tensors
        dx, dw = _factor_gradients(
            grad,
            x,
            _adapter_bank(compact, cu) if ctx.needs_input_grad[0] else compact,
            cu,
            input_grad=ctx.needs_input_grad[0],
            weight_grad=ctx.needs_input_grad[1],
        )
        if dw is not None:
            # Match expand followed by cast. Sum in the original adapter dtype.
            dw = dw.to(ctx.weight_dtype).view(-1, *compact.shape).sum(0)
        return dx, dw, None


def shared_adapter_linear(x: Tensor, weights: Tensor, cu: Tensor) -> Tensor:
    """Apply [adapter, out, in] in (expert, adapter) order, saving one bank."""
    if not _use_grouped_mm(x):
        experts = (cu.numel() - 1) // weights.size(0)
        bank = weights.expand(experts, *weights.shape).flatten(0, 1)
        return split_mm(x, bank.to(x.dtype).mT, offs=cu[1:])
    outputs = weights.size(1)
    pad_in, pad_out = -weights.size(2) % 8, -outputs % 8
    if pad_in or pad_out:
        weights = F.pad(weights, (0, pad_in, 0, pad_out))
    if pad_in:
        x = F.pad(x, (0, pad_in))
    out, _ = SharedAdapterLinear.apply(x.contiguous(), weights, cu)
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
        # Grouped BF16 GEMMs require 16-byte aligned strides. Pad odd ranks
        # inside the operation; the registered parameters retain their real rank.
        outputs = w.size(1)
        pad_in, pad_out = (-w.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_in, 0, pad_out))
        if pad_in:
            x = F.pad(x, (0, pad_in))
            replay = None
        if use_cute:
            from .cute_mlp import _FactorProjection

            out = _FactorProjection.apply(
                x.contiguous(), w.contiguous(), F.pad(ends, (1, 0))
            )
        else:
            # Fold the BF16 add into the epilogue without an extra wide buffer.
            fused = (
                residual
                if not pad_out and residual is not None and residual.dtype == x.dtype
                else None
            )
            out = _GroupedLinear.apply(
                x.contiguous(), w.contiguous(), ends, fused, replay
            )
            if fused is not None:
                return out
        out = out[:, :outputs]
    else:
        out = split_mm(x, w.mT, offs=ends)
    return out if residual is None else residual + out
