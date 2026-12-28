"""Portable grouped PyTorch reference for Loom's gated MoE operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

import torch
from torch import Tensor
from torch.nn import functional as F

from ...block_scaled_tensor import BlockScaledTensor
from ...layers.moe_config import MoEGradKeys
from ...numerics import DType
from ..autograd import Function, FunctionCtx
from .capture import project_down_lora
from .lora import expert_factors, grouped_deltas


@dataclass(frozen=True)
class ReloadableWeight:
    """Decode a freshly gathered expert projection separately for forward and backward."""

    shape: torch.Size
    device: torch.device
    load: Callable[[], Tensor | FP8BlockWeight]

    def dequantize(self) -> Tensor:
        weight = self.load()
        return weight if is_dense_weight(weight) else weight.dequantize()


if TYPE_CHECKING:
    from ..rounding import RoundingKey
    from .cute_mlp import ExpertWeight
    from .weights.fp8_block import FP8BlockWeight

    DecodableWeight = BlockScaledTensor | ReloadableWeight | FP8BlockWeight


def is_dense_weight(weight: ExpertWeight | None) -> TypeGuard[Tensor]:
    """Packed parameters have logical BF16 dtype but cannot feed a dense GEMM."""
    return isinstance(weight, Tensor) and not isinstance(weight, BlockScaledTensor)


def split_weight(
    weight: Tensor | DecodableWeight,
) -> tuple[Tensor | None, DecodableWeight | None]:
    """Save dense tensors through autograd and keep a decoder for frozen banks."""
    if isinstance(weight, BlockScaledTensor) or not isinstance(weight, Tensor):
        return None, weight
    return weight, None


class _EmptyCtx(FunctionCtx):
    gradients: list[tuple[torch.Size, torch.dtype]]


class _EmptyExperts(Function):
    @staticmethod
    def forward(ctx: _EmptyCtx, rows: Tensor, *params: Tensor) -> Tensor:
        # Packed weights cannot participate in a dense sum, even on empty slices.
        ctx.gradients = [(p.shape, p.grad_dtype or torch.float32) for p in params]
        return rows

    @staticmethod
    def backward(ctx: _EmptyCtx, grad: Tensor) -> tuple[Tensor, ...]:
        return grad, *(
            grad.new_zeros(shape, dtype=dtype) for shape, dtype in ctx.gradients
        )


def empty_expert_output(rows: Tensor, *operands: ExpertWeight | None) -> Tensor:
    """Keep every gradient edge on an idle expert owner without running a GEMM."""
    params = (p for p in operands if isinstance(p, Tensor) and p.requires_grad)
    return _EmptyExperts.apply(rows, *params)


def _packed_mm(rows: Tensor, matrices: Tensor, ends: Tensor) -> Tensor:
    from ..grouped_linear import split_mm

    if rows.is_cuda:
        return F.grouped_mm(rows, matrices, offs=ends)
    return split_mm(rows, matrices.to(rows.dtype), offs=ends)


class _ReferencePackedCtx(FunctionCtx):
    weight: DecodableWeight


class _ReferencePacked(Function):
    """Decode one bank for forward or dX, releasing the decoded bank after each."""

    @staticmethod
    def forward(
        ctx: _ReferencePackedCtx, x: Tensor, weight: DecodableWeight, ends: Tensor
    ) -> Tensor:
        ctx.weight = weight
        ctx.save_for_backward(ends)
        return _packed_mm(x, weight.dequantize().mT, ends)

    @staticmethod
    def backward(ctx: _ReferencePackedCtx, dy: Tensor) -> tuple[Tensor, None, None]:
        (ends,) = ctx.saved_tensors
        return (
            _packed_mm(dy.contiguous(), ctx.weight.dequantize(), ends),
            None,
            None,
        )


def _activation(
    gu: Tensor, delta_gate: Tensor | None, delta_up: Tensor | None, activation: str
) -> Tensor:
    # Scoring must round LoRA residuals to BF16 before applying the same
    # FP32 gate as the checkpointed training kernel.
    if gu.is_cuda and gu.dtype == torch.bfloat16 and gu.numel():
        from ..activation.gated import gated_activation

        return gated_activation(gu, delta_gate, delta_up, activation=activation)
    g, u = gu[:, ::2], gu[:, 1::2]
    if delta_gate is not None:
        assert delta_up is not None
        g, u = g + delta_gate, u + delta_up
    # CPU clipped SwiGLU rounds each operation in the activation dtype.
    if gu.is_cuda or activation != "clipped_swiglu":
        g, u = g.float(), u.float()
    if activation == "swiglu":
        return (F.silu(g) * u).to(gu.dtype)
    if activation == "clamped_swiglu":
        return (F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)).to(gu.dtype)
    if activation == "clipped_swiglu":
        g = g.clamp(max=7.0)
        return (g * torch.sigmoid(1.702 * g) * (u.clamp(-7.0, 7.0) + 1.0)).to(gu.dtype)
    if activation == "softcapped_swiglu":
        return (
            (4 * torch.tanh(g / 4)) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
        ).to(gu.dtype)
    raise ValueError(f"unknown MoE activation {activation}")


def _reference_projection(rows: Tensor, weight: ExpertWeight, ends: Tensor) -> Tensor:
    from ..grouped_linear import grouped_linear
    from .weights.blockscaled import NativePeerWeight

    if isinstance(weight, NativePeerWeight):
        return weight.project(rows, F.pad(ends, (1, 0)))
    if is_dense_weight(weight):
        return grouped_linear(rows, weight, ends)
    return _ReferencePacked.apply(rows, weight, ends)


def _bias_rows(bias: Tensor, ids: Tensor) -> Tensor:
    # On CPU, index_select backward rounds repeated BF16 bias gradients differently.
    return bias.index_select(0, ids) if bias.is_cuda else bias[ids]


def torch_mlp(
    x: Tensor,
    ends: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    lora: tuple[Tensor, ...] | None,
    *,
    shared_reduced: Tensor | None,
    adapter_ends: Tensor | None = None,
    activation: str = "swiglu",
    save_preactivation: DType | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    weight_format: DType | None = None,
    grad_keys: MoEGradKeys = MoEGradKeys(),
) -> Tensor:
    from ..grouped_linear import grouped_linear, shared_adapter_linear

    if not x.size(0):
        return empty_expert_output(
            x, shared_reduced, gate_up, down, gate_up_bias, down_bias, *(lora or ())
        )
    lora_ends = ends if adapter_ends is None else adapter_ends
    if gate_up_bias is not None or down_bias is not None:
        counts = torch.diff(ends, prepend=ends.new_zeros(1))
        ids = torch.arange(ends.numel(), device=x.device).repeat_interleave(
            counts, output_size=x.size(0)
        )

    def project(rows: Tensor, weight: ExpertWeight, key: RoundingKey | None) -> Tensor:
        if weight_format != DType.MXFP8 or not isinstance(weight, Tensor):
            return _reference_projection(rows, weight, ends)
        from .weights.mxfp8_training import mxfp8_project

        return mxfp8_project(rows, weight, F.pad(ends, (1, 0)), grad_key=key)

    gu = project(x, gate_up, grad_keys.gate_up)
    if gate_up_bias is not None:
        gu = gu + _bias_rows(gate_up_bias, ids).to(gu.dtype)
    deltas = da = None
    if lora is not None:
        gb, ub, da, db = expert_factors(lora, 0, x.dtype)
        assert shared_reduced is not None
        deltas = grouped_deltas(shared_reduced, gb, ub, lora_ends)
    z = None
    if activation in ("relu2", "clamped_relu2") or save_preactivation is not None:
        from .recompute import expert_activation

        act, z = expert_activation(
            gu, activation, save_preactivation, deltas=deltas, down_a=da, ends=lora_ends
        )
    else:
        act = _activation(gu, *(deltas or (None, None)), activation)
    y = project(act, down, grad_keys.down)
    if down_bias is not None:
        y = y + _bias_rows(down_bias, ids).to(y.dtype)
    if da is not None:
        if z is None:
            z = grouped_linear(act, da, lora_ends, use_cute=True)
        if adapter_ends is not None:
            return y + shared_adapter_linear(z, db, F.pad(adapter_ends, (1, 0)))
        y = y + project_down_lora(z, db)
    return y
