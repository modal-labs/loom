"""Frozen GPT-OSS experts with the checkpoint's packed E2M1 values and E8M0 scales."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.mxfp4_decode import decode_weight
from loom.numerics import DType

from ..blockscaled import NativeOperands
from .experts import Experts

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.moe.cute_mlp import ExpertBank


class PackedExperts(Experts):
    """Use the original MXFP4 checkpoint for native W4A8 or transient BF16."""

    storage_dtype = DType.MXFP4

    def __init__(
        self,
        config: GptOssConfig,
        *,
        device: torch.device | str | None = None,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(config, expert_range)
        self.native = NativeOperands()
        start, stop = self.expert_range
        resident_experts = stop - start
        for name, k, n in (
            ("gate_up_proj", self.hidden_size, 2 * self.intermediate_size),
            ("down_proj", self.intermediate_size, self.hidden_size),
        ):
            weight = BlockScaledTensor.expert_weight(
                self.storage_dtype, resident_experts, n, k, device=device
            )
            bias = torch.empty(resident_experts, n, dtype=torch.bfloat16, device=device)
            self.register_parameter(name, weight)
            self.register_parameter(
                name + "_bias", nn.Parameter(bias, requires_grad=False)
            )

    def shard(self, start: int, stop: int) -> None:
        super().shard(start, stop)
        self.clear_native_operands()

    def prepare_for_fsdp(self) -> None:
        """Release prepared operands so FSDP can reshard after every forward."""
        self.native = NativeOperands(reload=True)

    def clear_native_operands(self) -> None:
        self.native = NativeOperands(reload=self.native.reload)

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

    def _decode(self, name: str) -> Tensor:
        weight: BlockScaledTensor = getattr(self, name)
        return decode_weight(*weight.parts)

    def operands(self, pass_index: int = 0) -> tuple[ExpertBank, ExpertBank]:
        if self.forward_dtype == DType.BF16:
            # Decode a single projection on demand. Saving both decoded banks
            # for dX would retain BF16 copies for every layer until backward.
            from loom.kernels.moe.torch_mlp import ReloadableWeight

            def load(name: str) -> ReloadableWeight:
                weight: BlockScaledTensor = getattr(self, name)
                return ReloadableWeight(
                    weight.shape, weight.device, partial(self._decode, name)
                )

            return load("gate_up_proj"), load("down_proj")

        return self.native.get(self, self.activation_format)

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
        for operand in self.native.first or ():
            tensors.extend(
                (operand.forward_operand.qdata, operand.forward_operand.scale)
            )
        return sum(
            storage.nbytes() for storage in {t.untyped_storage() for t in tensors}
        )

    @property
    def backward_dtype(self) -> DType:
        return self.activation_format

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
            "resident_format": "mxfp4_e2m1_e8m0",
            "resident_dtype": self.storage_dtype.value,
            "forward_arithmetic": self.forward_dtype.value,
            "forward_activation_dtype": self.activation_format.value,
            "input_gradient_arithmetic": self.backward_dtype.value,
            "projection_backend": backend,
        }
