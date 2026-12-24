"""Prepare native or decoded projections from block-scaled checkpoint weights."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.mla import MLA
from loom.numerics import DType

if TYPE_CHECKING:
    from loom.kernels.moe.cute_mlp import ExpertWeight
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
    from loom.kernels.rounding import RoundingKey
    from loom.train import TrainingConfig

    from .moe import ExpertBank, RoutedModel

    NativeWeight = NativeMXFP4Weight | NativeNVFP4Weight | NativeMXFP8Weight
    Pair = tuple[NativeWeight, NativeWeight]


def _packed(weight: torch.Tensor) -> BlockScaledTensor:
    assert isinstance(weight, BlockScaledTensor)
    return weight


def _decode(bank: ExpertBank, *, down: bool) -> torch.Tensor | FP8BlockWeight:
    """Read the current parameters, including any fresh FSDP all-gather."""
    from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
    from loom.kernels.moe.weights.mxfp4_decode import decode_weight

    if bank.weight_format == DType.MXFP4:
        weight = bank.down_proj if down else bank.gate_up_proj
        return decode_weight(*_packed(weight).parts)

    def fp8(weight: torch.Tensor) -> FP8BlockWeight:
        packed = _packed(weight)
        return FP8BlockWeight(packed.blocks, packed.scales)

    if down:
        return fp8(bank.down_proj)
    return FP8BlockWeight.from_gate_up(fp8(bank.gate_proj), fp8(bank.up_proj))


def decoded_operands(bank: ExpertBank) -> tuple[ExpertWeight, ExpertWeight]:
    from loom.kernels.moe.torch_mlp import ReloadableWeight
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    if bank.weight_format not in (DType.MXFP4, DType.FP8_BLOCK):

        def packed(weight: torch.Tensor) -> InklingPackedWeight:
            w = _packed(weight)
            return InklingPackedWeight(w.format, *w.parts)

        return packed(bank.gate_up_proj), packed(bank.down_proj)

    # Graph replay matches loaders by function, bank and projection. Never
    # capture the temporary parameter tensors or a fresh anonymous function.
    gate_up = partial(_decode, bank, down=False)
    down = partial(_decode, bank, down=True)
    if bank.weight_format == DType.FP8_BLOCK and not bank.native.reload:
        return gate_up(), down()
    e, h, i = bank.down_proj.shape
    width = 2 * i if bank.activation.gated else i
    device = bank.down_proj.device
    return (
        ReloadableWeight(torch.Size((e, width, h)), device, gate_up),
        ReloadableWeight(bank.down_proj.shape, device, down),
    )


def _grad_keys(
    bank: ExpertBank, visit: int
) -> tuple[RoundingKey | None, RoundingKey | None]:
    layer = bank.grad_key
    if layer is None:
        return None, None
    # Looped models can use the streams of the equivalent unrolled layers.
    if visit and bank.repeat_grad_keys:
        layer = bank.repeat_grad_keys[visit - 1]
    gate, down = layer.site("gate_up_proj"), layer.site("down_proj")
    if visit and not bank.repeat_grad_keys:
        return gate.site("repeat"), down.site("repeat")
    return gate, down


class NativeOperands:
    """Cache the two packed projections while their checkpoint storage is resident."""

    def __init__(self, *, reload: bool = False) -> None:
        self.reload = reload
        self.stamp: tuple | None = None
        self.first: Pair | None = None
        self.repeat: dict[int, Pair] = {}

    def get(self, bank: ExpertBank, pass_index: int = 0) -> Pair:
        activation = bank.activation_format

        def prepare(visit: int) -> Pair:
            gate, down = _grad_keys(bank, visit)
            return (
                self._projection(lambda: bank.gate_up_proj, activation, gate),
                self._projection(lambda: bank.down_proj, activation, down),
            )

        if self.reload:
            return prepare(pass_index)

        def stamp() -> tuple:
            return (
                activation,
                bank.grad_key,
                bank.repeat_grad_keys,
                *(
                    (id(t), t._version)
                    for weight in (bank.gate_up_proj, bank.down_proj)
                    # A copy can bump only the wrapper's version.
                    for t in (weight, *_packed(weight).parts)
                ),
            )

        if self.first is None or self.stamp != stamp():
            # Padded storage needs version counters even when scoring first.
            with torch.inference_mode(False):
                self.first = prepare(0)
            self.stamp = stamp()
            self.repeat.clear()
        if not pass_index or bank.grad_key is None:
            return self.first

        # Repeated visits share the scale layout with independent rounding.
        if pass_index not in self.repeat:
            gate, down = _grad_keys(bank, pass_index)
            self.repeat[pass_index] = (
                replace(self.first[0], grad_key=gate),
                replace(self.first[1], grad_key=down),
            )
        return self.repeat[pass_index]

    def _projection(
        self,
        projection: Callable[[], torch.Tensor],
        activation: DType,
        key: RoundingKey | None,
    ) -> NativeWeight:
        from loom.kernels.moe.weights.blockscaled import (
            NativeMXFP4Weight,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        def load() -> NativeWeight:
            weight = _packed(projection())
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


def mxfp4_checkpoint_parts(
    bank: ExpertBank, prefix: str, data: str, scales: str
) -> dict[str, torch.Tensor]:
    """Expose per-expert destinations, interleaving gate and up when gated."""
    parts = {}
    projections = []
    if bank.activation.gated:
        projections.extend(
            [
                ("w1", bank.gate_up_proj, slice(0, None, 2)),
                ("w3", bank.gate_up_proj, slice(1, None, 2)),
            ]
        )
    else:
        projections.append(("w1", bank.gate_up_proj, slice(None)))
    projections.append(("w2", bank.down_proj, slice(None)))
    for key, weight, rows in projections:
        assert isinstance(weight, BlockScaledTensor)
        for offset, expert in enumerate(range(*bank.expert_range)):
            name = f"{prefix}.{expert}.{key}."
            parts[name + data] = weight.blocks[offset, rows].flatten(1)
            parts[name + scales] = weight.scales[offset, rows]
    return parts


def configure_fp4_training(model: RoutedModel, config: TrainingConfig) -> None:
    from loom.train import ActivationCheckpointing

    policy = config.activation_checkpointing
    model._checkpointed_fp4 = bool(policy and policy.whole_layer)
    model._configure_experts(config)
    for module in model.modules():
        if isinstance(module, MLA):
            module.save_values = model._save_preactivation is not None
            module.checkpoint_heads = policy is ActivationCheckpointing.LAYER_OFFLOAD
    if model._checkpointed_fp4:
        # Release duplicate interleaved scales between layers. The E2M1 data
        # always aliases the weights.
        for bank in model.expert_banks():
            bank.native = NativeOperands(reload=True)
