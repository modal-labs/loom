"""FP4 expert banks with native forward and MXFP8 backward operands."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.mla import MLA
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from .moe import ExpertBank, GatedMLP, RoutedModel

if TYPE_CHECKING:
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP4Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.train import TrainingConfig

    FP4Weight = NativeMXFP4Weight | NativeNVFP4Weight


def nvfp4_operand(
    packed: InklingPackedWeight, grad_rng: SeedGenerator | None
) -> NativeNVFP4Weight:
    """Use the model's checkpointed stream for both MXFP8 backward casts."""
    from loom.kernels.moe.weights.blockscaled import NativeNVFP4Weight

    return NativeNVFP4Weight.prepare(
        packed,
        adjoint_mode="dynamic-sr" if grad_rng is not None else "dynamic-rne",
        rounding_rng=grad_rng,
        grad_rng=grad_rng,
    )


class FP4ExpertBank(ExpertBank):
    backward_dtype = DType.MXFP8
    weight_format: DType
    grad_rng: SeedGenerator | None = None
    _reload_operands = False

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        expert_range: tuple[int, int] | None,
        *,
        activation: MoEActivation = MoEActivation.SWIGLU,
        activation_format: DType | None = None,
    ) -> None:
        from loom.kernels.moe.weights.blockscaled import validate_activation_format

        super().__init__(hidden, intermediate, experts, expert_range)
        self.activation = activation
        self._activation_format = (
            self.weight_format
            if activation_format is None
            else DType(activation_format)
        )
        validate_activation_format(self.weight_format, self.activation_format)
        self.allocate()

    @property
    def activation_format(self) -> DType:
        """Both projections use the same input format, including after FSDP reload."""
        return self._activation_format

    def set_activation_format(self, activation_format: DType) -> None:
        from loom.kernels.moe.weights.blockscaled import validate_activation_format

        target = DType(activation_format)
        validate_activation_format(self.weight_format, target)
        if target != self._activation_format:
            self._activation_format = target
            self.__dict__.pop("_prepared", None)

    def allocate(self, device: torch.device | None = None) -> None:
        raise NotImplementedError

    def prepare_for_fsdp(self) -> None:
        self.release_operands()

    def release_operands(self) -> None:
        """Rebuild the kernel's scale layout per call, including backward."""
        self._reload_operands = True
        self.__dict__.pop("_prepared", None)

    def _operand(self, name: str) -> FP4Weight:
        from loom.kernels.moe.weights.blockscaled import NativeMXFP4Weight
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        def load() -> FP4Weight:
            weight: BlockScaledTensor = getattr(self, name)
            if weight.format == DType.NVFP4:
                return nvfp4_operand(
                    InklingPackedWeight(weight.format, *weight.parts), self.grad_rng
                )
            return NativeMXFP4Weight.from_checkpoint(
                *weight.parts,
                grad_rng=self.grad_rng,
                activation_format=self.activation_format,
            )

        value = load()
        return replace(value, reload=load) if self._reload_operands else value

    def operands(self) -> tuple[FP4Weight, FP4Weight]:
        def prepare() -> tuple[FP4Weight, FP4Weight]:
            return self._operand("gate_up_proj"), self._operand("down_proj")

        if self._reload_operands:
            return prepare()
        # Scales are permuted once, the E2M1 data aliases checkpoint bytes.
        stamp = (
            id(self.grad_rng),
            self._activation_format,
            *(
                (id(t), t._version)
                for p in self.parameters(recurse=False)
                if isinstance(p, BlockScaledTensor)
                for t in p.parts
            ),
        )
        if getattr(self, "_stamp", None) != stamp or not hasattr(self, "_prepared"):
            self._prepared = prepare()
            self._stamp = stamp
        return self._prepared


class NVFP4ExpertBank(FP4ExpertBank):
    weight_format = DType.NVFP4

    def allocate(self, device: torch.device | None = None) -> None:
        h, i = self.hidden_size, self.intermediate_size
        start, stop = self.expert_range
        for name, n, k in (("gate_up_proj", 2 * i, h), ("down_proj", h, i)):
            packed = BlockScaledTensor(
                torch.empty(
                    (stop - start, n, k // 2), dtype=torch.uint8, device=device
                ),
                torch.empty(
                    (stop - start, n, k // 16), dtype=torch.float8_e4m3fn, device=device
                ),
                torch.empty(stop - start, dtype=torch.float32, device=device),
                format=self.weight_format,
            )
            setattr(self, name, nn.Parameter(packed, requires_grad=False))


class MXFP4ExpertBank(FP4ExpertBank):
    weight_format = DType.MXFP4

    def allocate(self, device: torch.device | None = None) -> None:
        start, stop = self.expert_range
        h, i = self.hidden_size, self.intermediate_size
        width = 2 * i if self.activation.gated else i
        for name, n, k in (("gate_up_proj", width, h), ("down_proj", h, i)):
            shape = (stop - start, n, k // 32)
            packed = BlockScaledTensor(
                torch.empty((*shape, 16), dtype=torch.uint8, device=device),
                torch.empty(shape, dtype=torch.uint8, device=device),
                format=self.weight_format,
            )
            setattr(self, name, nn.Parameter(packed, requires_grad=False))

    def checkpoint_parts(
        self, prefix: str, data: str, scales: str
    ) -> dict[str, torch.Tensor]:
        """Expose per-expert destinations, interleaving gate and up when gated."""
        parts = {}
        projections = []
        if self.activation.gated:
            projections.extend(
                [
                    ("w1", self.gate_up_proj, slice(0, None, 2)),
                    ("w3", self.gate_up_proj, slice(1, None, 2)),
                ]
            )
        else:
            projections.append(("w1", self.gate_up_proj, slice(None)))
        projections.append(("w2", self.down_proj, slice(None)))
        for key, weight, rows in projections:
            assert isinstance(weight, BlockScaledTensor)
            for offset, expert in enumerate(range(*self.expert_range)):
                name = f"{prefix}.{expert}.{key}."
                parts[name + data] = weight.blocks[offset, rows].flatten(1)
                parts[name + scales] = weight.scales[offset, rows]
        return parts


class FP4Model(RoutedModel):
    """Decoders with frozen FP4 experts and MXFP8 input gradients."""

    cp_attention_strategy = "all-gather"
    _compute = DType.MXFP4

    def configure_training(self, config: TrainingConfig) -> None:
        allowed = (DType.BF16, self._compute)
        if self._compute == DType.MXFP4:
            allowed = (DType.BF16, DType.MXFP4, DType.MXFP8)
        if config.expert_compute not in allowed:
            raise ValueError(f"This decoder uses native {self._compute.name} experts")
        if config.expert_grad_rounding not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        from loom.train import ActivationCheckpointing

        policy = config.activation_checkpointing
        self.checkpointing = policy
        self._save_preactivation = policy.preactivation if policy else None
        if config.expert_grad_rounding == "stochastic":
            from loom.kernels.rounding_rng import SeedGenerator

            rank = dist.get_rank() if dist.is_initialized() else 0
            self.rounding_rng = SeedGenerator(
                torch.initial_seed() ^ rank, next(self.parameters()).device
            )
        else:
            self.rounding_rng = None
        for module in self.modules():
            if isinstance(module, GatedMLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, MLA):
                module.save_values = self._save_preactivation is not None
                module.checkpoint_heads = (
                    policy is ActivationCheckpointing.LAYER_OFFLOAD
                )
        for bank in self.expert_banks():
            assert isinstance(bank, FP4ExpertBank)
            if config.expert_compute != DType.BF16:
                bank.set_activation_format(config.expert_compute)
            bank.grad_rng = self.rounding_rng
            # Layer checkpointing also releases the duplicate, interleaved
            # scales between layers. The E2M1 data always aliases the weights.
            if policy and policy.whole_layer:
                bank.release_operands()
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def expert_precision(self, pretrained: bool) -> dict[str, object]:
        bank = self.expert_banks()[0]
        assert isinstance(bank, FP4ExpertBank)
        return {
            **super().expert_precision(pretrained),
            "resident_dtype": self._compute,
            "forward_arithmetic": self._compute,
            "forward_activation_dtype": bank.activation_format,
            "input_gradient_arithmetic": DType.MXFP8,
        }
