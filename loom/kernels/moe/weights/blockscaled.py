"""Native Blackwell block-scaled forward and MXFP8 input gradients for frozen expert weights.

Forward consumes the checkpoint weight codes. Backward consumes an MXFP8
transpose quantized along its contraction axis. MXFP4 banks generate it inside
each backward. NVFP4 banks also support caching the transpose at preparation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, ClassVar, Literal, Self

import torch
from torch import Tensor

from loom.numerics import DType

from ...autograd import Function, FunctionCtx
from ...rounding_rng import SeedGenerator
from .inkling_quant import InklingPackedWeight

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ...rounding_rng import RoundingReservation
    from ..peer.pipeline import GateWaves


def validate_activation_format(weight: DType, activation: DType) -> None:
    """Weights and activations normally use the same format.

    On Blackwell, we also support MXFP4 weights with MXFP8 activations (W4A8).
    Both formats use E8M0 scales over blocks of 32 elements.
    """
    if activation != weight and (weight, activation) != (DType.MXFP4, DType.MXFP8):
        raise ValueError(f"{weight} expert weights do not support {activation} inputs")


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
    rounding: RoundingReservation | None = None,
) -> Tensor:
    from quack.blockscaled.operand import BlockScaledOperand, legacy_format_name

    from ...quack import gemm
    from ...quantization.blockscaled_cast import cast_mxfp8_rows, cast_nvfp4_rows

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
        values, scales = cast_mxfp8_rows(x.contiguous(), cu, rounding=rounding)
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
            from ...quantization.blockscaled_cast import cast_mxfp8_rows
            from ..peer.gate import gate_mm
            from ..peer.pipeline import project_waves

            weight = bank.forward_operand

            def project(rows: Tensor, local: Tensor, out: Tensor) -> None:
                q, scales = cast_mxfp8_rows(rows, local)
                gate_mm(
                    q,
                    weight.qdata,
                    local,
                    out,
                    fmt=DType.MXFP8,
                    scales=scales,
                    weight_scales=weight.scale,
                )

            return project_waves(x, bank.shape[1], waves, project)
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
        # Reserve in backward: forward checkpoint recomputation consumes no draws.
        rng = bank.grad_rng
        rounding = rng.reserve_rounding(grad.numel()) if rng is not None else None
        return (
            _project(grad, cu, bank.materialize_adjoint(), rounding=rounding),
            None,
            None,
            None,
        )


@dataclass(frozen=True)
class _NativeWeight:
    """GPU-ready block-scaled operands for one frozen [expert, output, input] projection."""

    weight_format: ClassVar[DType]
    activation_format: DType = field(kw_only=True)
    forward_operand: BlockScaledOperand
    cached_adjoint: BlockScaledOperand | None
    expert_scales: torch.Tensor | None = None
    grad_rng: SeedGenerator | None = field(default=None, kw_only=True, repr=False)
    reload: Callable[[], Self] | None = field(default=None, kw_only=True, repr=False)
    native_blockscaled = True

    def for_backward(self) -> Callable[[], Self]:
        """Keep resident operands, or reload from the owning module after FSDP gathers."""
        return self.reload or (lambda: self)

    def __post_init__(self) -> None:
        validate_activation_format(self.weight_format, self.activation_format)
        if self.grad_rng is not None and self.grad_rng.device != self.device:
            raise ValueError(
                "activation gradient SeedGenerator must be on the expert operand device"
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
        cls, bank: InklingPackedWeight, *, grad_rng: SeedGenerator | None = None
    ) -> Self:
        cls._validate(bank)
        transposed = InklingPackedWeight.quantize(bank.dequantize().mT, DType.MXFP8)
        return cls(
            _weight_operand(bank),
            _weight_operand(transposed),
            bank.expert_scales,
            activation_format=cls.weight_format,
            grad_rng=grad_rng,
        )

    def materialize_adjoint(
        self, *, rounding_rng: SeedGenerator | None = None, cu: Tensor | None = None
    ) -> BlockScaledOperand:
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
        if waves and not isinstance(self, NativeMXFP8Weight):
            raise ValueError("use the packed FP4 peer plan for FP4 waves")
        return _NativeProjection.apply(x, cu, self, waves)


@dataclass(frozen=True)
class NativeMXFP4Weight(_NativeWeight):
    """Packed W4A4 or W4A8 forward with a transient MXFP8 dX operand."""

    weight_format = DType.MXFP4
    activation_format: DType = field(default=DType.MXFP4, kw_only=True)

    @classmethod
    def from_checkpoint(
        cls,
        blocks: Tensor,
        scales: Tensor,
        *,
        grad_rng: SeedGenerator | None = None,
        activation_format: DType = DType.MXFP4,
    ) -> Self:
        """Wrap HF E2M1 bytes [E,N,K/32,16], repacking only their E8M0 scales."""
        from quack.blockscaled.operand import BlockScaledOperand
        from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

        validate_activation_format(cls.weight_format, activation_format)
        if (
            blocks.ndim != 4
            or blocks.size(-1) != 16
            or min(blocks.shape) == 0
            or blocks.size(1) % 32
            or (activation_format == DType.MXFP8 and blocks.size(2) % 4)
            or scales.shape != blocks.shape[:-1]
            or blocks.dtype != torch.uint8
            or scales.dtype != torch.uint8
            or scales.device != blocks.device
            or not blocks.is_contiguous()
        ):
            raise ValueError(
                "expected packed uint8 [E,N,K/32,16] blocks and corresponding scales, with N divisible by 32 and K divisible by 128 for W4A8"
            )
        if (
            not blocks.is_cuda
            or torch.cuda.get_device_capability(blocks.device)[0] != 10
        ):
            raise ValueError("native MXFP4 GEMMs require a Blackwell SM100/SM103 GPU")
        values = blocks.flatten(2).view(torch.float4_e2m1fn_x2)
        sf = pack_scale_2d_to_blocked_contig(scales)
        return cls(
            BlockScaledOperand.from_parts(values.mT, sf, "mxfp4", quant_dim=-2),
            None,
            grad_rng=grad_rng,
            activation_format=activation_format,
        )

    def materialize_adjoint(
        self, *, rounding_rng: SeedGenerator | None = None, cu: Tensor | None = None
    ) -> BlockScaledOperand:
        from .mxfp4_cast import requantize_mxfp4_adjoint

        return requantize_mxfp4_adjoint(self.forward_operand, cu=cu)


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
        grad_rng: SeedGenerator | None = None,
    ) -> Self:
        """Skip the cached transpose when FSDP discards the forward operand."""
        bank = load()
        cls._validate(bank)
        return cls(
            _weight_operand(bank),
            None,
            grad_rng=grad_rng,
            reload=lambda: cls.prepare(load(), grad_rng=grad_rng),
        )


AdjointMode = Literal["dynamic-sr", "dynamic-rne", "cached"]


@dataclass(frozen=True)
class NativeNVFP4Weight(_NativeWeight):
    """Native W4A4 forward and MXFP8 dX, with a transient or cached transpose."""

    weight_format = DType.NVFP4
    activation_format: DType = field(default=DType.NVFP4, kw_only=True)
    adjoint_mode: AdjointMode = "cached"
    rounding_rng: SeedGenerator | None = None
    _standalone_rng: SeedGenerator | None = field(default=None, repr=False)
    _replica_rounding: Tensor | None = field(default=None, kw_only=True, repr=False)

    @classmethod
    @torch.no_grad()
    def prepare(
        cls,
        bank: InklingPackedWeight,
        *,
        adjoint_mode: AdjointMode = "dynamic-sr",
        rounding_rng: SeedGenerator | None = None,
        grad_rng: SeedGenerator | None = None,
    ) -> Self:
        """Prepare the forward operand. Dynamic modes requantize once per backward.

        An explicit generator owns all weight draws, including on the peer path.
        Without one, peer execution uses the peer plan's generator and standalone
        projections use a bank-local generator seeded by the CPU PyTorch RNG.
        """
        if adjoint_mode == "cached":
            return super().prepare(bank, grad_rng=grad_rng)
        if adjoint_mode not in ("dynamic-sr", "dynamic-rne"):
            raise ValueError("adjoint_mode must be dynamic-sr, dynamic-rne or cached")
        cls._validate(bank)
        if rounding_rng is not None and rounding_rng.device != bank.device:
            raise ValueError("weight rounding_rng must be on the packed weight device")
        standalone_rng = None
        if adjoint_mode == "dynamic-sr" and rounding_rng is None:
            seed = int(
                torch.empty((), device="cpu", dtype=torch.int64).random_().item()
            )
            standalone_rng = SeedGenerator(seed, bank.device)
        return cls(
            _weight_operand(bank),
            None,
            bank.expert_scales,
            adjoint_mode,
            rounding_rng,
            standalone_rng,
            grad_rng=grad_rng,
        )

    def reserve_adjoint_rounding(
        self, rounding_rng: SeedGenerator | None
    ) -> RoundingReservation:
        """Reserve only the home weights, once per backward projection."""
        rng = self.rounding_rng or rounding_rng or self._standalone_rng
        assert rng is not None
        if rng.device != self.device:
            raise ValueError("weight rounding_rng must be on the packed weight device")
        return rng.reserve_rounding(prod(self.shape))

    @torch.no_grad()
    def materialize_adjoint(
        self, *, rounding_rng: SeedGenerator | None = None, cu: Tensor | None = None
    ) -> BlockScaledOperand:
        if self.cached_adjoint is not None:
            return self.cached_adjoint
        from .nvfp4_weight_cast import requantize_nvfp4_adjoint

        with torch.profiler.record_function(
            "Requantize NVFP4 weight transpose to MXFP8"
        ):
            reservation = None
            if self.adjoint_mode == "dynamic-sr" and self._replica_rounding is None:
                reservation = self.reserve_adjoint_rounding(rounding_rng)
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
        rng = bank.grad_rng
        rounding = rng.reserve_rounding(pre.numel()) if rng is not None else None
        codes, sf = _launch_gated_backward(
            pre, scales, grad, cu, ctx.activation, rounding
        )
        a = BlockScaledOperand.from_parts(codes, sf, "mxfp8_e4m3")
        dx = gemm(a, bank.materialize_adjoint(), cu_seqlens_m=cu, tuned=False)
        return (gather_sum(dx, inverse, ctx.topk),) + (None,) * 7
