"""Native Blackwell block-scaled forward and MXFP8 input gradients for frozen expert weights.

Only the forward operand stays resident. Backward builds an MXFP8 transpose
from the checkpoint codes and scales for each input gradient.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import training_gpu_family
from loom.numerics import DType

from ...autograd import Function, FunctionCtx
from ...rounding import RoundingKey, RoundingStream

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ...rounding import RoundingDraws
    from ..peer.pipeline import GateWaves
    from ..peer.projection import PackedRows


def validate_activation_format(weight: DType, activation: DType) -> None:
    """Weights and activations normally use the same format.

    On Blackwell, we also support MXFP4 weights with MXFP8 activations (W4A8).
    Both formats use E8M0 scales over blocks of 32 elements.
    """
    if activation != weight and (weight, activation) != (DType.MXFP4, DType.MXFP8):
        raise ValueError(f"{weight} expert weights do not support {activation} inputs")


def validate_projection_inputs(
    x: Tensor, cu: Tensor, shape: tuple[int, ...], device: torch.device
) -> None:
    if (
        x.ndim != 2
        or x.size(1) != shape[-1]
        or x.dtype != torch.bfloat16
        or cu.shape != (shape[0] + 1,)
        or cu.dtype != torch.int32
        or not cu.is_contiguous()
        or x.device != device
        or cu.device != device
    ):
        raise ValueError(
            "expected BF16 [rows,K] and contiguous int32 [experts+1] offsets on the bank device"
        )


def _weight_operand(bank: BlockScaledTensor, *, padding: int = 0) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    values = bank.blocks
    if bank.format == DType.MXFP4:
        if padding:
            values = torch.nn.functional.pad(values, (0, 0, 0, padding // 32))
        values = values.flatten(2)
    values = values.contiguous()
    if bank.format != DType.MXFP8:
        values = values.view(torch.float4_e2m1fn_x2)
    scales = pack_scale_2d_to_blocked_contig(bank.scales.view(torch.uint8))
    return BlockScaledOperand.from_parts(
        values.mT, scales, bank.format.value, quant_dim=-2
    )


@torch.no_grad()
def prepare_weight(
    bank: BlockScaledTensor,
    *,
    grad_key: RoundingKey | None = None,
    activation_format: DType | None = None,
) -> NativePeerWeight:
    """Pack scales once for a frozen expert bank. Keep the checkpoint codes."""
    fmt = bank.format
    activation = activation_format or fmt
    validate_activation_format(fmt, activation)
    if training_gpu_family(bank.device) != "blackwell":
        raise ValueError(
            "native block-scaled GEMMs require a Blackwell SM100/SM103 GPU"
        )
    if (
        bank.ndim != 3
        or not all(bank.shape)
        or any(size % 32 for size in bank.shape[-2:])
    ):
        raise ValueError("expected nonempty expert weights with widths divisible by 32")
    if fmt == DType.MXFP8 and bank.block_shape != (1, 32):
        bank = bank.packed_cast(DType.MXFP8)
    elif bank.block_shape[0] != 1:
        raise ValueError("native expert weights require rowwise block scales")
    # Mixed FP8/FP4 MMA unpacks FP4 via TMA in whole 128-column tiles.
    # Scale packing already zero-fills the final partial tile.
    pad = -bank.shape[-1] % 128 if activation != fmt else 0
    return NativePeerWeight(
        _weight_operand(bank, padding=pad),
        fmt,
        activation,
        k_padding=pad,
        expert_scales=bank.expert_scales,
        grad_key=grad_key,
    )


class _NativeProjectionCtx(FunctionCtx):
    load_bank: Callable[[], NativePeerWeight]
    input_width: int


class _NativeProjection(Function):
    @staticmethod
    def forward(
        ctx: _NativeProjectionCtx,
        x: Tensor,
        cu: Tensor,
        bank: NativePeerWeight,
        waves: GateWaves | None,
    ) -> Tensor:
        ctx.save_for_backward(cu)
        ctx.load_bank = bank.for_backward()
        ctx.input_width = x.size(1)
        if waves:
            if bank.weight_format != DType.MXFP8:
                raise ValueError("use the packed FP4 peer plan for FP4 waves")
            from ...blockscaled.rows import cast_mxfp8_rows
            from ..peer.gate import project_mxfp8_waves

            return project_mxfp8_waves(x, bank, waves, cast_mxfp8_rows)
        from ..peer.projection import project

        out = x.new_empty((x.size(0), bank.shape[1]))
        if x.size(0):
            project(bank.pack_rows(x.contiguous(), cu), bank.forward_operand, cu, out)
        return out

    @staticmethod
    def backward(
        ctx: _NativeProjectionCtx, grad: Tensor
    ) -> tuple[Tensor | None, None, None, None]:
        (cu,) = ctx.saved_tensors
        if not grad.size(0):
            return grad.new_empty((0, ctx.input_width)), None, None, None
        return ctx.load_bank().project_adjoint(grad, cu), None, None, None


@dataclass(frozen=True)
class NativePeerWeight:
    """GPU-ready block-scaled operands for one frozen [expert, output, input] projection."""

    forward_operand: BlockScaledOperand
    weight_format: DType
    activation_format: DType
    k_padding: int = field(default=0, kw_only=True)
    expert_scales: Tensor | None = field(default=None, kw_only=True)
    _replica_rounding: Tensor | None = field(default=None, kw_only=True, repr=False)
    grad_key: RoundingKey | None = field(default=None, kw_only=True, repr=False)
    reload: Callable[[], Self] | None = field(default=None, kw_only=True, repr=False)
    native_blockscaled = True

    def pack_rows(self, x: Tensor, cu: Tensor) -> PackedRows:
        """Pack activations once for local, scattered or replayed projections."""
        from ...blockscaled.mx_rows import cast_mxfp4_rows
        from ...blockscaled.rows import cast_mxfp8_rows, cast_nvfp4_rows

        if self.activation_format == DType.NVFP4:
            return cast_nvfp4_rows(x, cu, self.expert_scales)
        if self.activation_format == DType.MXFP4:
            return cast_mxfp4_rows(x, cu)
        q, s = cast_mxfp8_rows(x, cu, padded_width=self.forward_operand.shape[1])
        return q, s, None

    def activation_rounding(self) -> RoundingDraws | None:
        if self.grad_key is None:
            return None
        return self.grad_key.draws(RoundingStream.EXPERT_DY)

    def for_backward(self) -> Callable[[], Self]:
        """Keep resident operands, or reload from the owning module after FSDP gathers."""
        return self.reload or (lambda: self)

    def __post_init__(self) -> None:
        validate_activation_format(self.weight_format, self.activation_format)
        if (self.expert_scales is not None) != (self.weight_format == DType.NVFP4):
            raise ValueError("only nvfp4 requires one FP32 outer scale per expert")
        if self.grad_key is not None and self.grad_key.device != self.device:
            raise ValueError(
                "activation gradient RoundingKey must be on the expert operand device"
            )

    def adjoint_rounding(self) -> RoundingDraws | None:
        # Replicas use their owner's key for each expert instead of the local key.
        if (
            self.weight_format == DType.NVFP4
            and self.grad_key is not None
            and self._replica_rounding is None
        ):
            return self.grad_key.draws(RoundingStream.ADJOINT_WEIGHT)
        return None

    def materialize_adjoint(self, *, cu: Tensor | None = None) -> BlockScaledOperand:
        """Build a dX operand, optionally restricted to groups with rows in cu."""
        from ...blockscaled import MXFP8Buffers, convert

        e, n, k = self.shape
        return convert(
            self,
            MXFP8Buffers.empty((e, k, n), self.device),
            transpose=True,
            rounding=self.adjoint_rounding(),
            cu=cu,
        ).operand()

    def project_adjoint(
        self, grad: Tensor | tuple[Tensor, Tensor], cu: Tensor
    ) -> Tensor:
        """Project BF16 gradients or the MXFP8 rows produced by a fused backward."""
        from ...blockscaled.mxfp8 import operand
        from ...blockscaled.rows import cast_mxfp8_rows
        from ...quack import gemm

        if isinstance(grad, Tensor):
            if not grad.size(0):
                return grad.new_empty((0, self.shape[-1]))
            grad = cast_mxfp8_rows(
                grad.contiguous(), cu, rounding=self.activation_rounding()
            )
        weight = self.materialize_adjoint(cu=cu)
        return gemm(operand(*grad, -1), weight, cu_seqlens_m=cu, tuned=False)

    @property
    def shape(self) -> tuple[int, int, int]:
        e, k, n = self.forward_operand.shape
        return e, n, k - self.k_padding

    @property
    def device(self) -> torch.device:
        return self.forward_operand.qdata.device

    @property
    def storage_bytes(self) -> int:
        op = self.forward_operand
        outer = 0 if self.expert_scales is None else self.expert_scales.nbytes
        return op.qdata.nbytes + op.scale.nbytes + outer

    def project(
        self, x: Tensor, cu: Tensor, *, waves: GateWaves | None = None
    ) -> Tensor:
        """Inputs are BF16 [routed rows, K] and int32 E+1 cumulative row offsets."""
        validate_projection_inputs(x, cu, self.shape, self.device)
        return _NativeProjection.apply(x, cu, self, waves)


class _LocalGateCtx(FunctionCtx[Tensor, Tensor | None, Tensor, Tensor]):
    load_bank: Callable[[], NativePeerWeight]
    topk: int
    activation: str


class LocalGateActivation(Function):
    """Dispatch low-bit activations and encode the gate adjoint without BF16 intermediates."""

    @staticmethod
    def forward(
        ctx: _LocalGateCtx,
        x: Tensor,
        order: Tensor,
        inverse: Tensor,
        cu: Tensor,
        bank: NativePeerWeight,
        topk: int,
        activation: str,
        save: DType,
    ) -> Tensor:
        from ..peer.gate import local_gate_up
        from ..recompute import activate_and_save

        pre = local_gate_up(x.contiguous(), order, cu, bank, topk)
        act, saved, scales = activate_and_save(pre, None, None, activation, save)
        ctx.save_for_backward(saved, scales, cu, inverse)
        ctx.load_bank, ctx.topk, ctx.activation = bank.for_backward(), topk, activation
        return act

    @staticmethod
    def backward(ctx: _LocalGateCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        from ...activation.gated_mxfp8_backward import launch_gated_backward
        from ..routing.gather import gather_sum

        pre, scales, cu, inverse = ctx.saved_tensors
        bank = ctx.load_bank()
        packed = launch_gated_backward(
            pre, scales, grad, cu, ctx.activation, bank.activation_rounding()
        )
        dx = bank.project_adjoint(packed, cu)
        return (gather_sum(dx, inverse, ctx.topk),) + (None,) * 7
