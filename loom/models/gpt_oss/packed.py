"""Frozen GPT-OSS experts with the checkpoint's packed E2M1 values and E8M0 scales."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import TrainingGPU
from loom.kernels.moe.weights.mxfp4_decode import decode_weight
from loom.numerics import DType

from .experts import Experts

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.moe.cute_mlp import ExpertBank
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )


def packed_expert_formats(
    requested: DType, family: TrainingGPU | None
) -> tuple[DType, DType]:
    """Resolve resident storage and GEMM arithmetic for an MXFP4 checkpoint."""
    if family is None and requested != DType.BF16:
        raise ValueError("block-scaled experts require CUDA with BF16 operands")
    if requested == DType.FP8_BLOCK:
        raise ValueError("GPT-OSS checkpoints do not provide 128x128 scales")
    if family == "hopper" and requested.is_block_scaled:
        return requested, DType.BF16
    return DType.MXFP4, requested


class PackedExperts(Experts):
    """GPT-OSS checkpoint storage with transient or cached expert operands."""

    forward_dtype = DType.BF16
    _sharded = False

    def __init__(
        self,
        config: GptOssConfig,
        *,
        device: torch.device | str | None = None,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(config, expert_range)
        start, stop = self.expert_range
        resident_experts = stop - start
        for name, k, n in (
            ("gate_up_proj", self.hidden_size, 2 * self.intermediate_size),
            ("down_proj", self.intermediate_size, self.hidden_size),
        ):
            if k % 32:
                raise ValueError(
                    "A packed expert's input width must be divisible by 32"
                )
            shape = (resident_experts, n, k // 32)
            weight = BlockScaledTensor(
                torch.empty((*shape, 16), dtype=torch.uint8, device=device),
                torch.empty(shape, dtype=torch.uint8, device=device),
                format=DType.MXFP4,
            )
            self.register_parameter(name, nn.Parameter(weight, requires_grad=False))
            self.register_parameter(
                name + "_bias",
                nn.Parameter(
                    torch.empty(
                        (resident_experts, n), dtype=torch.bfloat16, device=device
                    ),
                    requires_grad=False,
                ),
            )

    def shard(self, start: int, stop: int) -> None:
        super().shard(start, stop)
        self.clear_native_operands()

    def prepare_for_fsdp(self) -> None:
        """Release prepared operands so FSDP can reshard after every forward."""
        self.clear_native_operands()
        self._sharded = True

    def clear_native_operands(self) -> None:
        self.__dict__.pop("_native_operands", None)
        self.__dict__.pop("_operand_stamp", None)

    @property
    def activation_format(self) -> DType:
        return DType.MXFP8 if self.forward_dtype == DType.MXFP4 else self.forward_dtype

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        # Derived CUDA views and scales must not keep the old device's storage alive.
        self.clear_native_operands()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        self.clear_native_operands()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _native_projection(
        self, name: str
    ) -> NativeMXFP4Weight | NativeNVFP4Weight | NativeMXFP8Weight:
        from loom.kernels.moe.weights.blockscaled import (
            NativeMXFP4Weight,
            NativeMXFP8Weight,
        )
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        key = self.grad_key.site(name) if self.grad_key else None

        # Resolve the parameter on each invocation. FSDP gathers it again before
        # backward and may replace its storage between the two calls.
        def packed() -> InklingPackedWeight:
            return InklingPackedWeight.quantize(self._decode(name), self.forward_dtype)

        if self.forward_dtype == DType.MXFP8:
            if self._sharded:
                return NativeMXFP8Weight.prepare_sharded(packed, grad_key=key)
            return NativeMXFP8Weight.prepare(packed(), grad_key=key)

        def prepare_fp4() -> NativeMXFP4Weight | NativeNVFP4Weight:
            if self.forward_dtype == DType.MXFP4:
                weight: BlockScaledTensor = getattr(self, name)
                operand = NativeMXFP4Weight.from_checkpoint(
                    *weight.parts,
                    grad_key=key,
                    activation_format=self.activation_format,
                )
                if operand.k_padding and not self._sharded:
                    # Keep the logical checkpoint view without retaining a
                    # second copy of all expert weights alongside the TMA rows.
                    codes = operand.forward_operand.qdata.mT.view(torch.uint8)
                    weight.blocks = codes.unflatten(-1, (-1, 16))[
                        :, :, : weight.scales.size(-1)
                    ]
                return operand
            if self.forward_dtype == DType.NVFP4:
                from ..fp4 import nvfp4_operand

                return nvfp4_operand(packed(), key)
            raise ValueError("unsupported native expert format")

        operand = prepare_fp4()
        return replace(operand, reload=prepare_fp4) if self._sharded else operand

    def _decode(self, name: str) -> Tensor:
        weight: BlockScaledTensor = getattr(self, name)
        if weight.format == DType.MXFP4:
            return decode_weight(*weight.parts)
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        return InklingPackedWeight(
            weight.format, weight.blocks, weight.scales, weight.expert_scales
        ).dequantize()

    @property
    def storage_dtype(self) -> DType:
        weight = self.gate_up_proj
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        assert isinstance(weight, BlockScaledTensor)
        return weight.format

    def prepare_storage(self, storage: DType) -> None:
        """Convert each frozen projection once before sharding, releasing its old bytes."""
        if storage == self.storage_dtype:
            return
        if self._sharded or self.storage_dtype != DType.MXFP4:
            raise ValueError(
                "reload the MXFP4 checkpoint before changing expert storage"
            )
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        self.clear_native_operands()
        for name in ("gate_up_proj", "down_proj"):
            packed = InklingPackedWeight.quantize(self._decode(name), storage)
            weight = BlockScaledTensor(
                packed.values,
                packed.block_scales,
                packed.expert_scales,
                format=storage,
            )
            setattr(self, name, nn.Parameter(weight, requires_grad=False))

    def operands(self) -> tuple[ExpertBank, ExpertBank]:
        """Cache prepared operands only when the owner retains its weights."""
        banks: dict[str, BlockScaledTensor] = {
            name: getattr(self, name) for name in ("gate_up_proj", "down_proj")
        }
        if self.forward_dtype == DType.BF16:
            # Decode a single projection on demand. Saving both decoded banks
            # for dX would retain BF16 copies for every layer until backward.
            from loom.kernels.moe.torch_mlp import ReloadableWeight

            def load(name: str) -> ReloadableWeight:
                weight = banks[name]
                return ReloadableWeight(
                    weight.shape, weight.device, partial(self._decode, name)
                )

            return load("gate_up_proj"), load("down_proj")

        def prepare() -> tuple[ExpertBank, ExpertBank]:
            return self._native_projection("gate_up_proj"), self._native_projection(
                "down_proj"
            )

        if self._sharded:
            return prepare()

        def stamp() -> tuple:
            return (
                self.forward_dtype,
                id(self.grad_key),
                *((id(t), t._version) for bank in banks.values() for t in bank.parts),
            )

        if getattr(self, "_operand_stamp", None) != stamp():
            # The first call can be scoring. Keep version counters on any
            # padded storage that becomes part of the checkpoint.
            with torch.inference_mode(False):
                self._native_operands = prepare()
            self._operand_stamp = stamp()
        return self._native_operands

    @property
    def logical_weight_elements(self) -> int:
        return self.gate_up_proj.numel() + self.down_proj.numel()

    @property
    def resident_projection_bytes(self) -> int:
        """Count checkpoint storage and any distinct prepared forward operands once."""
        tensors = []
        for weight in (self.gate_up_proj, self.down_proj):
            local = weight.to_local() if isinstance(weight, DTensor) else weight
            assert isinstance(local, BlockScaledTensor)
            tensors.extend(local.parts)
        for operand in getattr(self, "_native_operands", ()):
            tensors.extend(
                (operand.forward_operand.qdata, operand.forward_operand.scale)
            )
            if operand.cached_adjoint is not None:
                tensors.extend(
                    (operand.cached_adjoint.qdata, operand.cached_adjoint.scale)
                )
            if operand.expert_scales is not None:
                tensors.append(operand.expert_scales)
        return sum(
            storage.nbytes() for storage in {t.untyped_storage() for t in tensors}
        )

    @property
    def backward_dtype(self) -> DType:
        return DType.BF16 if self.forward_dtype == DType.BF16 else DType.MXFP8

    @property
    def precision_metadata(self) -> dict[str, Any]:
        plan = self.moe_plan
        if self.forward_dtype != DType.BF16:
            backend = "cute_blockscaled_grouped_mm"
        elif plan is not None and plan.backend == "cute":
            backend = "cute_transient_bf16_grouped_mm"
        elif plan is not None:
            backend = "hopper_transient_bf16"
        else:
            backend = "torch_transient_bf16"
        return {
            "resident_format": {
                DType.MXFP4: "mxfp4_e2m1_e8m0",
                DType.MXFP8: "mxfp8_e4m3_e8m0",
                DType.NVFP4: "nvfp4_e2m1_e4m3",
            }[self.storage_dtype],
            "resident_dtype": self.storage_dtype.value,
            "forward_arithmetic": self.forward_dtype.value,
            "forward_activation_dtype": self.activation_format.value,
            "input_gradient_arithmetic": self.backward_dtype.value,
            "projection_backend": backend,
        }
