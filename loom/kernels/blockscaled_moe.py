"""Native Blackwell block-scaled forward and MXFP8 input gradients for frozen expert weights.

The forward uses checkpoint weight codes unchanged. The input adjoint uses a
second frozen copy quantized along the transpose's contraction axis. BF16 input
vectors are dynamically rounded to MXFP8 or NVFP4. Output gradients use MXFP8.
The input adjoint uses deterministic nearest-even rounding and the straight-through
estimator. Inkling pretraining uses stochastic rounding for its transpose.
"""

from dataclasses import dataclass

import torch

from ..numerics import DType
from .inkling_quant import InklingPackedWeight


def _weight_operand(bank):
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    nvfp4 = bank.format == DType.NVFP4
    values = bank.values.view(torch.float4_e2m1fn_x2) if nvfp4 else bank.values
    scales = pack_scale_2d_to_blocked_contig(bank.block_scales.view(torch.uint8))
    scales = scales.view(torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu)
    fmt = "nvfp4" if nvfp4 else "mxfp8_e4m3"
    return BlockScaledOperand.from_parts(values.mT, scales, fmt, quant_dim=-2)


def _project(x, cu, w, expert_scales=None):
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.gemm_interface import gemm
    from .inkling_dequant_cuda import (
        cast_mxfp8_rows,
        cast_nvfp4_rows,
        rescale_nvfp4_output,
    )

    if x.size(0) == 0:
        return x.new_empty((0, w.shape[-1]))
    if expert_scales is not None:
        values, scales, outer = cast_nvfp4_rows(x.contiguous(), cu, expert_scales)
        a = BlockScaledOperand.from_parts(values, scales, "nvfp4")
        accumulator = gemm(a, w, cu_seqlens_m=cu, out_dtype=torch.float32, tuned=False)
        return rescale_nvfp4_output(accumulator, outer)
    values, scales = cast_mxfp8_rows(x.contiguous(), cu)
    a = BlockScaledOperand.from_parts(values, scales, "mxfp8_e4m3")
    return gemm(a, w, cu_seqlens_m=cu, tuned=False)


class _NativeProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cu, bank):
        ctx.save_for_backward(cu)
        ctx.weight = bank.adjoint_operand
        return _project(x, cu, bank.forward_operand, bank.expert_scales)

    @staticmethod
    def backward(ctx, grad):
        (cu,) = ctx.saved_tensors
        return _project(grad, cu, ctx.weight), None, None


@dataclass(frozen=True)
class _NativeWeight:
    """GPU-ready block-scaled operands for one frozen [expert, output, input] projection."""

    forward_operand: object
    adjoint_operand: object
    expert_scales: torch.Tensor | None = None
    native_blockscaled = True

    @classmethod
    @torch.no_grad()
    def prepare(cls, bank: InklingPackedWeight):
        if bank.format != cls.weight_format:
            raise ValueError(
                f"this native weight requires {cls.weight_format} checkpoint weights"
            )
        if (
            bank.device.type != "cuda"
            or torch.cuda.get_device_capability(bank.device)[0] != 10
        ):
            raise ValueError(
                "native Inkling block-scaled GEMMs require a Blackwell SM100/SM103 GPU"
            )
        if any(size % 32 for size in bank.shape[-2:]):
            raise ValueError(
                "native block-scaled GEMM requires expert input/output widths divisible by 32"
            )
        # Keep the release's scales for forward. Re-encode only the adjoint:
        # groups of K columns become groups of output channels after transposing.
        transposed = InklingPackedWeight.quantize(bank.dequantize().mT, DType.MXFP8)
        return cls(
            _weight_operand(bank), _weight_operand(transposed), bank.expert_scales
        )

    @property
    def shape(self):
        e, k, n = self.forward_operand.shape
        return (e, n, k)

    @property
    def device(self):
        return self.forward_operand.qdata.device

    @property
    def storage_bytes(self):
        return sum(
            t.nbytes
            for op in (self.forward_operand, self.adjoint_operand)
            for t in (op.qdata, op.scale)
        ) + (0 if self.expert_scales is None else self.expert_scales.nbytes)

    def project(self, x, cu):
        """Inputs are BF16 [routed rows, K] and int32 E+1 cumulative row offsets."""
        if (
            x.ndim != 2
            or x.size(-1) != self.shape[-1]
            or x.dtype != torch.bfloat16
            or cu.shape != (self.shape[0] + 1,)
            or cu.dtype != torch.int32
            or not cu.is_contiguous()
            or x.device != self.device
            or cu.device != self.device
        ):
            raise ValueError(
                "expected BF16 [rows,K] and contiguous int32 [experts+1] offsets on the bank device"
            )
        return _NativeProjection.apply(x, cu, self)


class NativeMXFP8Weight(_NativeWeight):
    """Native A8W8 forward, native MXFP8 dX, frozen base."""

    weight_format = DType.MXFP8


class NativeNVFP4Weight(_NativeWeight):
    """Native A4W4 forward, native MXFP8 dX with nearest-even requantization."""

    weight_format = DType.NVFP4
