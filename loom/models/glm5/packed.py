"""Frozen GLM routed experts in block FP8 or native MXFP8."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.torch_mlp import ReloadableWeight
from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight


class FP8BlockExpertBank(ExpertBank):
    """Keep separate 128×128 scale grids until decoding interleaved gate/up rows."""

    forward_dtype = DType.BF16
    _reload_operands = False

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
            ("gate_proj", intermediate, hidden),
            ("up_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            weight = BlockScaledTensor(
                torch.empty(stop - start, n, k, dtype=torch.float8_e4m3fn),
                torch.empty(stop - start, n // 128, k // 128, dtype=torch.float32),
                format=DType.FP8_BLOCK,
            )
            self.register_parameter(name, nn.Parameter(weight, requires_grad=False))

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        for name in ("gate_proj", "up_proj", "down_proj"):
            yield self, name
        yield from self.sharded_lora_leaves()

    def prepare_for_fsdp(self) -> None:
        self._reload_operands = True

    def _packed(self, name: str) -> FP8BlockWeight:
        if name == "gate_up_proj":
            return FP8BlockWeight.from_gate_up(
                self._packed("gate_proj"), self._packed("up_proj")
            )
        weight: BlockScaledTensor = getattr(self, name)
        return FP8BlockWeight(weight.blocks, weight.scales)

    def operands(
        self,
    ) -> (
        tuple[FP8BlockWeight, FP8BlockWeight]
        | tuple[ReloadableWeight, ReloadableWeight]
    ):
        if not self._reload_operands:
            return self._packed("gate_up_proj"), self._packed("down_proj")
        # E-FSDP replaces gathered parameters between forward and backward.
        e, h, i = self.down_proj.shape
        device = self.down_proj.device
        return (
            ReloadableWeight(
                torch.Size((e, 2 * i, h)), device, partial(self._packed, "gate_up_proj")
            ),
            ReloadableWeight(
                self.down_proj.shape, device, partial(self._packed, "down_proj")
            ),
        )


class MXFP8ExpertBank(ExpertBank):
    weight_format = DType.MXFP8
    backward_dtype = DType.MXFP8
    _reload_operands = False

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
            return NativeMXFP8Weight.prepare(packed, grad_key=key)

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
                for t in p.parts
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
        self, x: Tensor, indices: Tensor, scores: Tensor, *, repeat: bool = False
    ) -> Tensor:
        if not repeat or self.grad_key is None:
            return super().forward(x, indices, scores)
        assert self.moe_plan is not None
        return self.run(self.moe_plan, x, indices, scores, *self.operands(repeat=True))
