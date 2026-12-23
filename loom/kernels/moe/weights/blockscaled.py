"""Native Blackwell block-scaled forward and MXFP8 input gradients for frozen expert weights.

Forward consumes the checkpoint weight codes. Backward consumes an MXFP8
transpose quantized along its contraction axis. MXFP4 banks generate it inside
each backward. NVFP4 banks also support caching the transpose at preparation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import prod
from secrets import randbits
from typing import TYPE_CHECKING, ClassVar, Literal, Self

import torch
from torch import Tensor

from loom.numerics import DType

from ...autograd import Function, FunctionCtx
from ...rounding import RoundingKey, RoundingStream
from .inkling_quant import InklingPackedWeight

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ...rounding import RoundingDraws
    from ..peer.pipeline import GateWaves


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


def _weight_operand(bank: InklingPackedWeight) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    nvfp4 = bank.format == DType.NVFP4
    values = bank.values.view(torch.float4_e2m1fn_x2) if nvfp4 else bank.values
    scales = pack_scale_2d_to_blocked_contig(bank.block_scales.view(torch.uint8))
    scales = scales.view(torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu)
    fmt = "nvfp4" if nvfp4 else "mxfp8_e4m3"
    return BlockScaledOperand.from_parts(values.mT, scales, fmt, quant_dim=-2)


def _project(
    x: Tensor,
    cu: Tensor,
    w: BlockScaledOperand,
    expert_scales: Tensor | None = None,
    *,
    activation_format: DType | None = None,
    rounding: RoundingDraws | None = None,
) -> Tensor:
    from quack.blockscaled.operand import BlockScaledOperand, legacy_format_name

    from ...blockscaled_cast import cast_mxfp8_rows, cast_nvfp4_rows
    from ...quack import gemm

    if x.size(0) == 0:
        return x.new_empty((0, w.shape[-1]))
    if activation_format is None:
        activation_format = DType(legacy_format_name(w.format))
    if activation_format == DType.NVFP4:
        from ..peer.gate import gate_mm

        assert expert_scales is not None
        values, scales, outer = cast_nvfp4_rows(x.contiguous(), cu, expert_scales)
        out = x.new_empty((x.size(0), w.shape[-1]))
        gate_mm(
            values,
            w.qdata,
            cu,
            out,
            fmt=DType.NVFP4,
            scales=scales,
            weight_scales=w.scale,
            outer=outer,
            pipelined=False,
        )
        return out
    if activation_format == DType.MXFP4:
        from .mxfp4_cast import cast_mxfp4_rows

        a = cast_mxfp4_rows(x.contiguous(), cu)
    else:
        values, scales = cast_mxfp8_rows(
            x.contiguous(), cu, rounding=rounding, padded_width=w.shape[1]
        )
        a = BlockScaledOperand.from_parts(values, scales, "mxfp8_e4m3")
    return gemm(a, w, cu_seqlens_m=cu, tuned=False)


class _NativeProjectionCtx(FunctionCtx):
    load_bank: Callable[[], _NativeWeight]
    input_width: int


class _NativeProjection(Function):
    @staticmethod
    def forward(
        ctx: _NativeProjectionCtx,
        x: Tensor,
        cu: Tensor,
        bank: _NativeWeight,
        waves: GateWaves | None,
    ) -> Tensor:
        ctx.save_for_backward(cu)
        ctx.load_bank = bank.for_backward()
        ctx.input_width = x.size(1)
        if waves:
            if not isinstance(bank, NativeMXFP8Weight):
                raise ValueError("use the packed FP4 peer plan for FP4 waves")
            from ...blockscaled_cast import cast_mxfp8_rows
            from ..peer.gate import project_mxfp8_waves

            return project_mxfp8_waves(x, bank, waves, cast_mxfp8_rows)
        return _project(
            x,
            cu,
            bank.forward_operand,
            bank.expert_scales,
            activation_format=bank.activation_format,
        )

    @staticmethod
    def backward(
        ctx: _NativeProjectionCtx, grad: Tensor
    ) -> tuple[Tensor | None, None, None, None]:
        (cu,) = ctx.saved_tensors
        if not grad.size(0):
            return grad.new_empty((0, ctx.input_width)), None, None, None
        bank = ctx.load_bank()
        rounding = bank.activation_rounding(grad.numel())
        dx = _project(grad, cu, bank.materialize_adjoint(), rounding=rounding)
        return dx, None, None, None


@dataclass(frozen=True)
class _NativeWeight:
    """GPU-ready block-scaled operands for one frozen [expert, output, input] projection."""

    weight_format: ClassVar[DType]
    activation_format: DType = field(kw_only=True)
    forward_operand: BlockScaledOperand
    cached_adjoint: BlockScaledOperand | None
    expert_scales: torch.Tensor | None = None
    grad_key: RoundingKey | None = field(default=None, kw_only=True, repr=False)
    reload: Callable[[], Self] | None = field(default=None, kw_only=True, repr=False)
    native_blockscaled = True

    def activation_rounding(self, n: int) -> RoundingDraws | None:
        if self.grad_key is None:
            return None
        return self.grad_key.draws(n, RoundingStream.EXPERT_DY)

    def for_backward(self) -> Callable[[], Self]:
        """Keep resident operands, or reload from the owning module after FSDP gathers."""
        return self.reload or (lambda: self)

    def __post_init__(self) -> None:
        validate_activation_format(self.weight_format, self.activation_format)
        if self.grad_key is not None and self.grad_key.device != self.device:
            raise ValueError(
                "activation gradient RoundingKey must be on the expert operand device"
            )

    @classmethod
    def _validate(cls, bank: InklingPackedWeight) -> None:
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

    @classmethod
    @torch.no_grad()
    def prepare(
        cls, bank: InklingPackedWeight, *, grad_key: RoundingKey | None = None
    ) -> Self:
        cls._validate(bank)
        transposed = InklingPackedWeight.quantize(bank.dequantize().mT, DType.MXFP8)
        return cls(
            _weight_operand(bank),
            _weight_operand(transposed),
            bank.expert_scales,
            activation_format=cls.weight_format,
            grad_key=grad_key,
        )

    def materialize_adjoint(self, *, cu: Tensor | None = None) -> BlockScaledOperand:
        """Build a dX operand, optionally restricted to groups with rows in cu."""
        assert self.cached_adjoint is not None
        return self.cached_adjoint

    @property
    def shape(self) -> tuple[int, int, int]:
        e, k, n = self.forward_operand.shape
        return (e, n, k)

    @property
    def device(self) -> torch.device:
        return self.forward_operand.qdata.device

    @property
    def storage_bytes(self) -> int:
        return sum(
            t.nbytes
            for op in (self.forward_operand, self.cached_adjoint)
            if op is not None
            for t in (op.qdata, op.scale)
        ) + (0 if self.expert_scales is None else self.expert_scales.nbytes)

    def project(
        self, x: Tensor, cu: Tensor, *, waves: GateWaves | None = None
    ) -> Tensor:
        """Inputs are BF16 [routed rows, K] and int32 E+1 cumulative row offsets."""
        validate_projection_inputs(x, cu, self.shape, self.device)
        return _NativeProjection.apply(x, cu, self, waves)


@dataclass(frozen=True)
class NativeMXFP4Weight(_NativeWeight):
    """Packed W4A4 or W4A8 forward with a transient MXFP8 dX operand."""

    weight_format = DType.MXFP4
    activation_format: DType = field(default=DType.MXFP4, kw_only=True)
    k_padding: int = field(default=0, kw_only=True)

    @property
    def shape(self) -> tuple[int, int, int]:
        e, k, n = self.forward_operand.shape
        return e, n, k - self.k_padding

    @classmethod
    def from_checkpoint(
        cls,
        blocks: Tensor,
        scales: Tensor,
        *,
        grad_key: RoundingKey | None = None,
        activation_format: DType = DType.MXFP4,
    ) -> Self:
        """Wrap HF E2M1 bytes [E,N,K/32,16] and repack their E8M0 scales."""
        from quack.blockscaled.operand import BlockScaledOperand
        from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

        validate_activation_format(cls.weight_format, activation_format)
        if (
            blocks.ndim != 4
            or blocks.size(-1) != 16
            or min(blocks.shape) == 0
            or blocks.size(1) % 32
            or scales.shape != blocks.shape[:-1]
            or blocks.dtype != torch.uint8
            or scales.dtype != torch.uint8
            or scales.device != blocks.device
        ):
            raise ValueError(
                "expected packed uint8 [E,N,K/32,16] blocks and corresponding scales, with N divisible by 32"
            )
        if (
            not blocks.is_cuda
            or torch.cuda.get_device_capability(blocks.device)[0] != 10
        ):
            raise ValueError("native MXFP4 GEMMs require a Blackwell SM100/SM103 GPU")
        # Mixed FP8/FP4 MMA unpacks FP4 via TMA, which needs whole 128-wide
        # tiles. Scale packing already zero-fills the final partial tile.
        pad = -blocks.size(2) % 4 if activation_format == DType.MXFP8 else 0
        if pad:
            blocks = torch.nn.functional.pad(blocks, (0, 0, 0, pad))
        values = blocks.contiguous().flatten(2).view(torch.float4_e2m1fn_x2)
        sf = pack_scale_2d_to_blocked_contig(scales)
        return cls(
            BlockScaledOperand.from_parts(values.mT, sf, "mxfp4", quant_dim=-2),
            None,
            grad_key=grad_key,
            activation_format=activation_format,
            k_padding=pad * 32,
        )

    def materialize_adjoint(self, *, cu: Tensor | None = None) -> BlockScaledOperand:
        from .mxfp4_cast import requantize_mxfp4_adjoint

        return requantize_mxfp4_adjoint(self.forward_operand, k=self.shape[2], cu=cu)


@dataclass(frozen=True)
class NativeMXFP8Weight(_NativeWeight):
    """Native W8A8 forward, native MXFP8 dX, frozen base."""

    weight_format = DType.MXFP8
    activation_format: DType = field(default=DType.MXFP8, kw_only=True)

    @classmethod
    def prepare_sharded(
        cls,
        load: Callable[[], InklingPackedWeight],
        *,
        grad_key: RoundingKey | None = None,
    ) -> Self:
        """Skip the cached transpose when FSDP discards the forward operand."""
        bank = load()
        cls._validate(bank)
        return cls(
            _weight_operand(bank),
            None,
            grad_key=grad_key,
            reload=lambda: cls.prepare(load(), grad_key=grad_key),
        )


AdjointMode = Literal["dynamic-sr", "dynamic-rne", "cached"]


@dataclass(frozen=True)
class NativeNVFP4Weight(_NativeWeight):
    """Native W4A4 forward and MXFP8 dX, with a transient or cached transpose."""

    weight_format = DType.NVFP4
    activation_format: DType = field(default=DType.NVFP4, kw_only=True)
    adjoint_mode: AdjointMode = "cached"
    _replica_rounding: Tensor | None = field(default=None, kw_only=True, repr=False)

    @classmethod
    @torch.no_grad()
    def prepare(
        cls,
        bank: InklingPackedWeight,
        *,
        adjoint_mode: AdjointMode = "dynamic-sr",
        grad_key: RoundingKey | None = None,
    ) -> Self:
        """Prepare the forward operand. Dynamic modes requantize once per backward."""
        if adjoint_mode == "cached":
            return super().prepare(bank, grad_key=grad_key)
        if adjoint_mode not in ("dynamic-sr", "dynamic-rne"):
            raise ValueError("adjoint_mode must be dynamic-sr, dynamic-rne or cached")
        cls._validate(bank)
        return cls(
            _weight_operand(bank),
            None,
            bank.expert_scales,
            adjoint_mode,
            grad_key=grad_key,
        )

    def adjoint_rounding(self) -> RoundingDraws:
        key = self.grad_key or RoundingKey(randbits(64), self.device)
        return key.draws(prod(self.shape), RoundingStream.ADJOINT_WEIGHT)

    @torch.no_grad()
    def materialize_adjoint(self, *, cu: Tensor | None = None) -> BlockScaledOperand:
        if self.cached_adjoint is not None:
            return self.cached_adjoint
        from .nvfp4_weight_cast import requantize_nvfp4_adjoint

        with torch.profiler.record_function(
            "Requantize NVFP4 weight transpose to MXFP8"
        ):
            reservation = None
            if self.adjoint_mode == "dynamic-sr" and self._replica_rounding is None:
                reservation = self.adjoint_rounding()
            assert self.expert_scales is not None
            return requantize_nvfp4_adjoint(
                self.forward_operand,
                self.expert_scales,
                rounding=reservation,
                replica_rounding=self._replica_rounding,
            )


NativeFP4Weight = NativeMXFP4Weight | NativeNVFP4Weight
NativePeerWeight = NativeFP4Weight | NativeMXFP8Weight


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
        from quack.blockscaled.operand import BlockScaledOperand

        from ...activation.gated_mxfp8_backward import _launch_gated_backward
        from ...quack import gemm
        from ..routing.gather import gather_sum

        pre, scales, cu, inverse = ctx.saved_tensors
        bank = ctx.load_bank()
        rounding = bank.activation_rounding(pre.numel())
        codes, sf = _launch_gated_backward(
            pre, scales, grad, cu, ctx.activation, rounding
        )
        a = BlockScaledOperand.from_parts(codes, sf, "mxfp8_e4m3")
        dx = gemm(a, bank.materialize_adjoint(), cu_seqlens_m=cu, tuned=False)
        return (gather_sum(dx, inverse, ctx.topk),) + (None,) * 7
