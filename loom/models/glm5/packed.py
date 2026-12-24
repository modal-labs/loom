"""Frozen GLM-5.4 routed expert weights in native MXFP8."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
    from loom.layers.moe import PartialMix


class MXFP8ExpertBank(ExpertBank):
    weight_format = DType.MXFP8
    backward_dtype = DType.MXFP8
    _reload_operands = False
    ceil_mxfp8_scale = False

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        expert_range: tuple[int, int] | None,
    ) -> None:
        super().__init__(hidden, intermediate, experts, expert_range)
        start, stop = self.expert_range
        for name, n, k in (
            ("gate_up_proj", 2 * intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            weight = BlockScaledTensor(
                torch.empty(stop - start, n, k, dtype=torch.float8_e4m3fn),
                torch.empty(stop - start, n, k // 32, dtype=torch.uint8),
                format=self.weight_format,
            )
            self.register_parameter(name, nn.Parameter(weight, requires_grad=False))

    def prepare_for_fsdp(self) -> None:
        self._reload_operands = True
        self.__dict__.pop("_prepared", None)

    def _operand(self, name: str, repeat: bool = False) -> NativeMXFP8Weight:
        from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
        from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

        key = self.grad_key.site(name) if self.grad_key else None
        if repeat and key:
            key = key.site("repeat")

        def load() -> NativeMXFP8Weight:
            weight: BlockScaledTensor = getattr(self, name)
            packed = InklingPackedWeight(weight.format, *weight.parts)
            operand = NativeMXFP8Weight.prepare(packed, grad_key=key)
            return replace(operand, ceil_mxfp8_scale=self.ceil_mxfp8_scale)

        value = load()
        return replace(value, reload=load) if self._reload_operands else value

    def operands(
        self, *, repeat: bool = False
    ) -> tuple[NativeMXFP8Weight, NativeMXFP8Weight]:
        if self._reload_operands:
            return self._operand("gate_up_proj", repeat), self._operand(
                "down_proj", repeat
            )
        # Reuse the kernel's scale layout across loop passes and CUDA graph replays.
        stamp = (
            id(self.grad_key),
            *(
                (id(t), t._version)
                for p in self.parameters(recurse=False)
                if isinstance(p, BlockScaledTensor)
                for t in (p, *p.parts)
            ),
        )
        if getattr(self, "_stamp", None) != stamp or not hasattr(self, "_prepared"):

            def passes(name: str) -> tuple[NativeMXFP8Weight, NativeMXFP8Weight]:
                first = self._operand(name)
                key = first.grad_key
                second = replace(first, grad_key=key.site("repeat")) if key else first
                return first, second

            self._prepared = passes("gate_up_proj"), passes("down_proj")
            self._stamp = stamp
        gate, down = self._prepared
        return gate[repeat], down[repeat]

    def forward(
        self,
        x: Tensor,
        indices: Tensor,
        scores: Tensor,
        *,
        repeat: bool = False,
        mix: PartialMix | None = None,
    ) -> Tensor:
        if mix is None and (not repeat or self.grad_key is None):
            return super().forward(x, indices, scores)
        if self.moe_plan is None:
            raise RuntimeError(
                "Repeated or sampler-ordered expert execution requires a peer workspace"
            )
        return self.run(
            self.moe_plan, x, indices, scores, *self.operands(repeat=repeat), mix=mix
        )
