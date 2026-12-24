"""Frozen GLM experts with independent gate and up FP8 scale grids."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.torch_mlp import ReloadableWeight
from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
from loom.numerics import DType

from ..moe import ExpertBank


class FP8BlockExpertBank(ExpertBank):
    """Keep separate 128×128 scale grids until decoding interleaved gate/up rows."""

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
            setattr(
                self,
                name,
                BlockScaledTensor.expert_weight(DType.FP8_BLOCK, stop - start, n, k),
            )

    def precision_metrics(self, mxfp8_training: bool) -> dict[str, object]:
        return {
            **super().precision_metrics(mxfp8_training),
            "resident_dtype": DType.FP8_BLOCK,
        }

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
        pass_index: int = 0,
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
