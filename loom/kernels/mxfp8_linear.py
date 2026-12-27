"""Blackwell MXFP8 projections with frozen 1×32 or trainable 32×32 weights."""

from __future__ import annotations

import torch
from torch import Tensor

from ..block_scaled_tensor import BlockScaledTensor, MXFP8Parameter
from ..hardware import training_gpu_family
from ..numerics import DType
from .autograd import Function, FunctionCtx
from .blockscaled import MXFP8Buffers, convert
from .blockscaled.mxfp8 import activation_parts, operand
from .rounding import RoundingKey


def _project(
    x: Tensor, values_t: Tensor, scales: Tensor, key: RoundingKey | None = None
) -> Tensor:
    from .quack import gemm

    qx, sx, _, _ = activation_parts(x.reshape(-1, x.size(-1)), None, True, False, key)
    assert qx is not None and sx is not None
    y = gemm(operand(qx, sx, -1), operand(values_t, scales, -2), tuned=False)
    return y.resize_((*x.shape[:-1], values_t.size(1)))


class _FrozenMXFP8MatmulCtx(FunctionCtx[Tensor, Tensor]):
    grad_key: RoundingKey | None


class FrozenMXFP8Matmul(Function):
    """Dense matmul with packed MXFP8 projections.

    Checkpoint codes for forward and requantize the transpose for dX. This is
    used for LoRA training with models that natively quantize attention
    projections or shared experts to MXFP8.
    """

    @staticmethod
    def forward(
        ctx: _FrozenMXFP8MatmulCtx,
        x: Tensor,
        weight: BlockScaledTensor,
        grad_key: RoundingKey | None,
    ) -> Tensor:
        from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

        n, k = weight.shape
        if weight.format != DType.MXFP8 or weight.block_shape != (1, 32) or n % 32:
            raise ValueError(
                "MXFP8 linear requires 1×32 blocks and 32-aligned output width"
            )
        if x.device != weight.device or training_gpu_family(x.device) != "blackwell":
            raise ValueError("MXFP8 linear requires a shared Blackwell GPU")
        if x.dtype != torch.bfloat16 or x.size(-1) != k:
            raise ValueError("MXFP8 linear requires a matching BF16 input")
        values, scales = weight.parts
        if not values.is_contiguous() or not scales.is_contiguous():
            raise ValueError(
                "MXFP8 linear requires contiguous weight blocks and scales"
            )
        ctx.grad_key = grad_key
        ctx.save_for_backward(values, scales)
        if not x.numel():
            return x.new_empty((*x.shape[:-1], n))
        with torch.cuda.device(x.device):
            sw = pack_scale_2d_to_blocked_contig(scales)
            return _project(x, values.T, sw)

    @staticmethod
    def backward(ctx: _FrozenMXFP8MatmulCtx, dy: Tensor) -> tuple[Tensor, None, None]:
        from .moe.weights.blockscaled import prepare_weight

        values, scales = ctx.saved_tensors
        if not dy.numel():
            return dy.new_empty((*dy.shape[:-1], values.size(1))), None, None
        with torch.cuda.device(dy.device):
            # Use the same MXFP8 transpose as a single frozen expert.
            weight = BlockScaledTensor(values[None], scales[None], format=DType.MXFP8)
            adj = prepare_weight(weight).materialize_adjoint()
            dx = _project(dy, adj.qdata[0], adj.scale, ctx.grad_key)
        return dx, None, None


class _LinearCtx(
    FunctionCtx[Tensor | None, Tensor | None, Tensor | None, Tensor | None]
):
    weight_dtype: torch.dtype
    width: int
    grad_key: RoundingKey | None


class _Linear(Function):
    @staticmethod
    def forward(
        ctx: _LinearCtx, x: Tensor, weight: Tensor, grad_key: RoundingKey | None
    ) -> Tensor:
        from .quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        # An unset override reports the leaf dtype. FSDP may temporarily set
        # grad_dtype=None to defer accumulation casts until reduce-scatter.
        ctx.weight_dtype = weight.grad_dtype or torch.float32
        ctx.width = weight.size(1)
        ctx.grad_key = grad_key
        if not x.numel():
            return x.new_empty((0, weight.size(0)))
        with torch.cuda.device(x.device):
            if isinstance(weight, MXFP8Parameter):
                values, sw = weight.blocks, weight.gemm_scales()
                # Keep the logical parameter so FSDP can reshard between passes.
                saved, st = weight, None
            else:
                qw, sw, st = convert(
                    weight,
                    MXFP8Buffers.empty(weight.shape, weight.device, adjoint=need_dx),
                )
                saved = values = qw[0]
            qx, sx, vx, sv = activation_parts(x, None, True, need_dw)
            assert qx is not None and sx is not None
            y = gemm(operand(qx, sx, -1), operand(values.T, sw, -2), tuned=False)
        ctx.save_for_backward(saved if need_dx else None, st, vx, sv)
        # Trim the padded rows without returning a view from a custom Function.
        return y.resize_(x.size(0), weight.size(0))

    @staticmethod
    def backward(
        ctx: _LinearCtx, dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        from .quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        if not dy.numel():
            dx = dy.new_empty((0, ctx.width)) if need_dx else None
            dw = (
                dy.new_zeros((dy.size(1), ctx.width), dtype=ctx.weight_dtype)
                if need_dw
                else None
            )
            return dx, dw, None
        weight, st, vx, sv = ctx.saved_tensors
        dx = dw = None
        with torch.cuda.device(dy.device):
            qy, sy, vy, ys = activation_parts(dy, None, need_dx, need_dw, ctx.grad_key)
            if need_dx:
                assert qy is not None and sy is not None
                assert weight is not None
                if isinstance(weight, MXFP8Parameter):
                    values, st = weight.blocks, weight.gemm_scales(transpose=True)
                else:
                    assert st is not None
                    values = weight
                dx = gemm(operand(qy, sy, -1), operand(values, st, -2), tuned=False)[
                    : dy.size(0)
                ]
            if need_dw:
                assert vy is not None and ys is not None
                assert vx is not None and sv is not None
                dw = gemm(
                    operand(vy.T, ys, -1),
                    operand(vx, sv, -2),
                    out_dtype=ctx.weight_dtype,
                    tuned=False,
                )
        return dx, dw, None


def mxfp8_linear(
    input: Tensor, weight: Tensor, *, grad_key: RoundingKey | None = None
) -> Tensor:
    """Project BF16 rows using a native MXFP8 or dense [out, in] weight.

    A rounding key enables independent stochastic rounding of dY for dX and dW.
    Token counts may be ragged. Padded rows contribute zero to dW.

    This is used for full fine-tuning with `training_precision=DType.MXFP8`.
    """
    if (
        weight.ndim != 2
        or input.ndim == 0
        or input.size(-1) != weight.size(1)
        or any(d < 1 or d % 32 for d in weight.shape)
    ):
        raise ValueError("MXFP8 linear needs matching widths divisible by 32")
    if input.dtype != torch.bfloat16 or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MXFP8 linear needs BF16 input and BF16 or FP32 weight")
    if (
        input.device != weight.device
        or training_gpu_family(input.device) != "blackwell"
    ):
        raise ValueError("MXFP8 linear requires a shared Blackwell GPU")
    if not torch.is_grad_enabled():
        # FunctionCtx.needs_input_grad only checks requires_grad on its inputs.
        input, weight = input.detach(), weight.detach()
    y = _Linear.apply(input.reshape(-1, weight.size(1)), weight, grad_key)
    return y.reshape(*input.shape[:-1], weight.size(0))
