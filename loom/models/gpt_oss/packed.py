"""Frozen GPT-OSS experts with the checkpoint's packed E2M1 values and E8M0 scales."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.kernels.mxfp4_reference import decode_weight, reference_projection
from loom.numerics import DType

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.blockscaled_moe import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.expert_lora import ExpertLoRA


class PackedExperts(BlockScaledModule):
    """HF checkpoint names and raw storage, with a differentiable grouped reference."""

    expert_lora: ExpertLoRA
    gate_up_proj: BlockScaledTensor
    down_proj: BlockScaledTensor
    gate_up_proj_bias: nn.Parameter
    down_proj_bias: nn.Parameter
    forward_dtype = DType.BF16
    grad_rng: SeedGenerator | None = None
    projection_backend = "triton_decode_bf16_grouped_mm"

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

    def native_projections(
        self,
    ) -> tuple[Tensor | NativeMXFP4Weight | NativeNVFP4Weight | NativeMXFP8Weight, ...]:
        """Prepare owner-local operands once and invalidate them when weights change."""
        from loom.kernels.blockscaled_moe import (
            NativeMXFP4Weight,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )
        from loom.kernels.inkling_quant import InklingPackedWeight

        banks = self.gate_up_proj.parts, self.down_proj.parts
        if self.forward_dtype == DType.BF16:
            # Decode only this layer. The checkpoint remains in the original MXFP4 layout.
            return tuple(decode_weight(*bank) for bank in banks)
        stamp = (
            self.forward_dtype,
            id(self.grad_rng),
            *((id(t), t._version) for bank in banks for t in bank),
        )
        if getattr(self, "_operand_stamp", None) != stamp:
            if self.forward_dtype == DType.MXFP4:
                operands = tuple(
                    NativeMXFP4Weight.from_checkpoint(*bank, grad_rng=self.grad_rng)
                    for bank in banks
                )
            elif self.forward_dtype == DType.MXFP8:
                operands = tuple(
                    NativeMXFP8Weight.prepare(
                        InklingPackedWeight.quantize(decode_weight(*bank), DType.MXFP8),
                        grad_rng=self.grad_rng,
                    )
                    for bank in banks
                )
            elif self.forward_dtype == DType.NVFP4:
                # NVFP4 uses a different scale encoding. Requantize once from the
                # canonical checkpoint and retain it for portable checkpoint saves.
                operands = tuple(
                    NativeNVFP4Weight.prepare(
                        InklingPackedWeight.quantize(decode_weight(*bank), DType.NVFP4),
                        adjoint_mode="dynamic-rne",
                        grad_rng=self.grad_rng,
                    )
                    for bank in banks
                )
            else:
                raise ValueError("unsupported native expert format")
            self._native_operands = operands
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
        return {
            "resident_format": "mxfp4_e2m1_e8m0",
            "forward_arithmetic": self.forward_dtype.value,
            "input_gradient_arithmetic": self.backward_dtype.value,
            "projection_backend": self.projection_backend,
        }

    def forward(
        self,
        hidden_states: Tensor,
        router_indices: Tensor,
        routing_weights: Tensor,
        source_lora: Tensor | None = None,
    ) -> Tensor:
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
        gate, up = gate_up[:, ::2], gate_up[:, 1::2]
        adapter = getattr(self, "expert_lora", None)
        if adapter is not None:
            adapter, groups = adapter.route_rows(tokens, ends)
            gate_delta, up_delta = adapter.gate_up(
                states, tokens, ends, groups, source_lora
            )
            gate, up = gate + gate_delta, up + up_delta
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.alpha)
        activated = (up + 1) * glu
        out = reference_projection(activated, ends, *self.down_proj.parts)
        out = out + self.down_proj_bias.index_select(0, experts)
        if adapter is not None:
            out = out + adapter.down(activated, ends, groups)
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
