"""Block-scaled expert banks with native forward and MXFP8 backward operands."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.mla import MLA
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from .moe import ExpertBank, GatedMLP, RoutedModel

if TYPE_CHECKING:
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.train import TrainingConfig

    NativeWeight = NativeMXFP4Weight | NativeNVFP4Weight | NativeMXFP8Weight
    Pair = tuple[NativeWeight, NativeWeight]


class NativeExpertBank(ExpertBank):
    backward_dtype = DType.MXFP8
    weight_format: DType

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
        self.forward_dtype = self.weight_format
        self.native = NativeOperands()
        self.activation_format = (
            self.weight_format
            if activation_format is None
            else DType(activation_format)
        )
        validate_activation_format(self.weight_format, self.activation_format)
        self.allocate()

    def precision_metrics(self, mxfp8_training: bool) -> dict[str, object]:
        return {
            **super().precision_metrics(mxfp8_training),
            "resident_dtype": self.weight_format,
            "forward_arithmetic": self.weight_format,
            "forward_activation_dtype": self.activation_format,
            "input_gradient_arithmetic": self.backward_dtype,
        }

    def allocate(self, device: torch.device | None = None) -> None:
        start, stop = self.expert_range
        h, i = self.hidden_size, self.intermediate_size
        width = 2 * i if self.activation.gated else i
        for name, n, k in (("gate_up_proj", width, h), ("down_proj", h, i)):
            setattr(
                self,
                name,
                BlockScaledTensor.expert_weight(
                    self.weight_format, stop - start, n, k, device=device
                ),
            )

    def prepare_for_fsdp(self) -> None:
        self.native = NativeOperands(reload=True)

    def operands(self, pass_index: int = 0) -> Pair:
        return self.native.get(self, self.activation_format, pass_index)


class NativeOperands:
    """Cache the two packed projections while their checkpoint storage is resident."""

    def __init__(self, *, reload: bool = False) -> None:
        self.reload = reload
        self.stamp: tuple | None = None
        self.first: Pair | None = None
        self.repeat: Pair | None = None

    def get(self, bank: ExpertBank, activation: DType, pass_index: int = 0) -> Pair:
        def prepare() -> Pair:
            return (
                self._projection(
                    bank, "gate_up_proj", activation, pass_index if self.reload else 0
                ),
                self._projection(
                    bank, "down_proj", activation, pass_index if self.reload else 0
                ),
            )

        if self.reload:
            return prepare()

        def stamp() -> tuple:
            return (
                id(bank.grad_key),
                *(
                    (id(t), t._version)
                    for p in (bank.gate_up_proj, bank.down_proj)
                    if isinstance(p, BlockScaledTensor)
                    for t in p.parts
                ),
            )

        if self.first is None or self.stamp != stamp():
            # Padded GPT-OSS storage needs version counters even when scoring first.
            with torch.inference_mode(False):
                self.first = prepare()
            self.stamp = stamp()
            self.repeat = None
        if not pass_index or bank.grad_key is None:
            return self.first

        # GLM's second visit shares the scale layout with independent rounding.
        if self.repeat is None:

            def repeat(weight: NativeWeight) -> NativeWeight:
                assert weight.grad_key is not None
                return replace(weight, grad_key=weight.grad_key.site("repeat"))

            self.repeat = repeat(self.first[0]), repeat(self.first[1])
        return self.repeat

    def _projection(
        self, bank: ExpertBank, name: str, activation: DType, pass_index: int
    ) -> NativeWeight:
        from loom.kernels.moe.weights.blockscaled import (
            NativeMXFP4Weight,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        key = bank.grad_key.site(name) if bank.grad_key else None
        if pass_index and key:
            key = key.site("repeat")

        def load() -> NativeWeight:
            weight: BlockScaledTensor = getattr(bank, name)
            if weight.format == DType.MXFP4:
                value = NativeMXFP4Weight.from_checkpoint(
                    *weight.parts,
                    grad_key=key,
                    activation_format=activation,
                )
                if value.k_padding and not self.reload:
                    # Keep only the logical checkpoint view of the padded TMA rows.
                    codes = value.forward_operand.qdata.mT.view(torch.uint8)
                    weight.blocks = codes.unflatten(-1, (-1, 16))[
                        :, :, : weight.scales.size(-1)
                    ]
                return value
            packed = InklingPackedWeight(weight.format, *weight.parts)
            if weight.format == DType.NVFP4:
                return NativeNVFP4Weight.prepare(packed, grad_key=key)
            return NativeMXFP8Weight.prepare(packed, grad_key=key)

        value = load()
        return replace(value, reload=load) if self.reload else value


class MXFP8ExpertBank(NativeExpertBank):
    weight_format = DType.MXFP8


class NVFP4ExpertBank(NativeExpertBank):
    weight_format = DType.NVFP4


class MXFP4ExpertBank(NativeExpertBank):
    weight_format = DType.MXFP4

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


def configure_fp4_training(model: RoutedModel, config: TrainingConfig) -> None:
    from loom.train import ActivationCheckpointing

    policy = config.activation_checkpointing
    model.checkpointing = policy
    model._save_preactivation = policy.preactivation if policy else None
    for module in model.modules():
        if isinstance(module, GatedMLP):
            module.save_preactivation = model._save_preactivation
        elif isinstance(module, MLA):
            module.save_values = model._save_preactivation is not None
            module.checkpoint_heads = policy is ActivationCheckpointing.LAYER_OFFLOAD
    model.configure_expert_rounding(config.expert_grad_rounding)
    for bank in model.expert_banks():
        assert isinstance(bank, NativeExpertBank)
        # Layer checkpointing also releases the duplicate, interleaved
        # scales between layers. The E2M1 data always aliases the weights.
        if policy and policy.whole_layer:
            bank.native = NativeOperands(reload=True)
    if config.parallelism.ep == 1:
        model._prepare_experts()
