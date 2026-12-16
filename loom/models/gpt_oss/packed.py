"""Frozen GPT-OSS experts with the checkpoint's packed E2M1 values and E8M0 scales."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.hardware import TrainingGPU
from loom.kernels.moe.mxfp4_reference import decode_weight, reference_projection
from loom.numerics import DType

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.moe.blockscaled import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.cute_mlp import ExpertBank
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.expert_lora import ExpertLoRA
    from loom.layers.moe import MoEPlan

    from .experts import DenseExperts


def packed_expert_formats(requested: DType, family: TrainingGPU) -> tuple[DType, DType]:
    """Resolve resident storage and GEMM arithmetic for an MXFP4 checkpoint."""
    if requested == DType.FP8_BLOCK:
        raise ValueError("GPT-OSS checkpoints do not provide 128x128 scales")
    if family == "hopper" and requested.is_block_scaled:
        return requested, DType.BF16
    return DType.MXFP4, requested


def eager_activation(
    bank: DenseExperts | PackedExperts,
    pre: Tensor,
    states: Tensor,
    tokens: Tensor,
    ends: Tensor,
    source_lora: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    """Activation and down adapter for the GPT-OSS reference path."""
    adapter = getattr(bank, "expert_lora", None)
    gate_delta = up_delta = groups = None
    if adapter is not None:
        adapter, groups = adapter.route_rows(tokens, ends)
        gate_delta, up_delta = adapter.gate_up(
            states, tokens, ends, groups, source_lora
        )
    save = bank.save_preactivation
    if save is not None and pre.is_cuda:
        from loom.kernels.moe.recompute import checkpointed_activation

        if (bank.alpha, bank.limit) != (1.702, 7):
            raise ValueError(
                "GPT-OSS activation replay requires alpha=1.702 and limit=7"
            )
        if adapter is None:
            return checkpointed_activation(pre, None, None, "clipped_swiglu", save)
        assert gate_delta is not None and up_delta is not None
        return adapter.checkpointed_down(
            pre, gate_delta, up_delta, ends, groups, "clipped_swiglu", save
        )
    gate, up = pre[:, ::2], pre[:, 1::2]
    if gate_delta is not None and up_delta is not None:
        gate, up = gate + gate_delta, up + up_delta
    gate = gate.clamp(max=bank.limit)
    up = up.clamp(min=-bank.limit, max=bank.limit)
    activated = (up + 1) * (gate * torch.sigmoid(gate * bank.alpha))
    delta = adapter.down(activated, ends, groups) if adapter is not None else None
    return activated, delta


class PackedExperts(BlockScaledModule):
    """HF checkpoint names and raw storage, with a differentiable grouped reference."""

    expert_lora: ExpertLoRA
    moe_plan: MoEPlan | None = None
    expert_group: torch.distributed.ProcessGroup | None = None
    gate_up_proj: BlockScaledTensor
    down_proj: BlockScaledTensor
    gate_up_proj_bias: nn.Parameter
    down_proj_bias: nn.Parameter
    save_preactivation: DType | None = None
    forward_dtype = DType.BF16
    _sharded = False
    grad_rng: SeedGenerator | None = None

    def __init__(
        self,
        config: GptOssConfig,
        *,
        device: torch.device | str | None = None,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        # LoRA factors initialize in global expert order before the mesh slices them.
        self.num_experts = config.num_local_experts
        self.loaded_expert_range = expert_range
        resident_experts = self.num_experts
        if expert_range is not None:
            start, stop = expert_range
            if not 0 <= start < stop <= self.num_experts:
                raise ValueError("invalid GPT-OSS checkpoint expert interval")
            resident_experts = stop - start
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.alpha = getattr(config, "swiglu_alpha", 1.702)
        self.limit = getattr(config, "swiglu_limit", 7.0)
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

    def prepare_for_fsdp(self) -> None:
        """Release prepared operands so FSDP can reshard after every forward."""
        self.clear_native_operands()
        self._sharded = True

    def clear_native_operands(self) -> None:
        self.__dict__.pop("_native_operands", None)
        self.__dict__.pop("_operand_stamp", None)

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
        from loom.kernels.moe.blockscaled import (
            NativeMXFP4Weight,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )
        from loom.kernels.moe.inkling_quant import InklingPackedWeight

        # Resolve the parameter on each invocation. FSDP gathers it again before
        # backward and may replace its storage between the two calls.
        def packed() -> InklingPackedWeight:
            return InklingPackedWeight.quantize(self._decode(name), self.forward_dtype)

        if self.forward_dtype == DType.MXFP8:
            if self._sharded:
                return NativeMXFP8Weight.prepare_sharded(packed, grad_rng=self.grad_rng)
            return NativeMXFP8Weight.prepare(packed(), grad_rng=self.grad_rng)

        def prepare_fp4() -> NativeMXFP4Weight | NativeNVFP4Weight:
            if self.forward_dtype == DType.MXFP4:
                weight: BlockScaledTensor = getattr(self, name)
                return NativeMXFP4Weight.from_checkpoint(
                    *weight.parts, grad_rng=self.grad_rng
                )
            if self.forward_dtype == DType.NVFP4:
                return NativeNVFP4Weight.prepare(
                    packed(), adjoint_mode="dynamic-rne", grad_rng=self.grad_rng
                )
            raise ValueError("unsupported native expert format")

        operand = prepare_fp4()
        return replace(operand, reload=prepare_fp4) if self._sharded else operand

    def _decode(self, name: str) -> Tensor:
        weight: BlockScaledTensor = getattr(self, name)
        if weight.format == DType.MXFP4:
            return decode_weight(*weight.parts)
        from loom.kernels.moe.inkling_quant import InklingPackedWeight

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
        from loom.kernels.moe.inkling_quant import InklingPackedWeight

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

    def native_projections(self) -> tuple[ExpertBank, ...]:
        """Cache prepared operands only when the owner retains its weights."""
        banks = {"gate_up_proj": self.gate_up_proj, "down_proj": self.down_proj}
        if self.forward_dtype == DType.BF16:
            # Decode a single projection on demand. Saving both decoded banks
            # for dX would retain BF16 copies for every layer until backward.
            from loom.kernels.moe.torch_mlp import ReloadableWeight

            return tuple(
                ReloadableWeight(
                    weight.shape, weight.device, partial(self._decode, name)
                )
                for name, weight in banks.items()
            )
        if self._sharded:
            return tuple(self._native_projection(name) for name in banks)
        stamp = (
            self.forward_dtype,
            id(self.grad_rng),
            *((id(t), t._version) for bank in banks.values() for t in bank.parts),
        )
        if getattr(self, "_operand_stamp", None) != stamp:
            self._native_operands = tuple(
                self._native_projection(name) for name in banks
            )
            self._operand_stamp = stamp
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
        if plan is None:
            backend = "triton_decode_bf16_grouped_mm"
        elif self.forward_dtype != DType.BF16:
            backend = "cute_blockscaled_grouped_mm"
        elif plan.backend == "cute":
            backend = "cute_transient_bf16_grouped_mm"
        else:
            backend = "hopper_transient_bf16"
        return {
            "resident_format": {
                DType.MXFP4: "mxfp4_e2m1_e8m0",
                DType.MXFP8: "mxfp8_e4m3_e8m0",
                DType.NVFP4: "nvfp4_e2m1_e4m3",
            }[self.storage_dtype],
            "resident_dtype": self.storage_dtype.value,
            "forward_arithmetic": self.forward_dtype.value,
            "input_gradient_arithmetic": self.backward_dtype.value,
            "projection_backend": backend,
        }

    def forward(
        self,
        hidden_states: Tensor,
        router_indices: Tensor,
        routing_weights: Tensor,
        source_lora: Tensor | None = None,
    ) -> Tensor:
        if self.moe_plan is not None:
            from .experts import routed_forward

            return routed_forward(self, hidden_states, router_indices, routing_weights)
        states = hidden_states.reshape(-1, self.hidden_size)
        top_k = router_indices.shape[-1]
        ordered, choices = router_indices.sort(dim=-1)
        experts, permutation = ordered.flatten().sort()
        tokens = permutation // top_k
        ends = torch.searchsorted(
            experts, torch.arange(1, self.num_experts + 1, device=experts.device)
        ).int()
        x = states.index_select(0, tokens)
        gate_up = reference_projection(x, ends, *self.gate_up_proj.parts)
        gate_up = gate_up + self.gate_up_proj_bias.index_select(0, experts)
        activated, down_delta = eager_activation(
            self, gate_up, states, tokens, ends, source_lora
        )
        out = reference_projection(activated, ends, *self.down_proj.parts)
        out = out + self.down_proj_bias.index_select(0, experts)
        if down_delta is not None:
            out = out + down_delta
        scores = routing_weights.gather(1, choices).flatten()
        out = (out * scores[permutation, None]).to(states.dtype)
        ordered = (
            torch.empty_like(out)
            .index_copy_(0, permutation, out)
            .view(-1, top_k, self.hidden_size)
        )
        summed = ordered[:, 0]
        for i in range(1, top_k):
            summed = summed + ordered[:, i]
        return summed.reshape_as(hidden_states)
