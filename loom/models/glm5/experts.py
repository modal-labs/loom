from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
from loom.numerics import DType

from ..moe import ExpertBank


class _GlmMXFP8Weight(NativeMXFP8Weight):
    ceil_mxfp8_scale = True


class MXFP8ExpertBank(ExpertBank):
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
            packed = BlockScaledTensor(
                torch.empty((stop - start, n, k), dtype=torch.float8_e4m3fn),
                torch.empty((stop - start, n, k // 32), dtype=torch.uint8),
                format=DType.MXFP8,
            )
            self.register_parameter(name, nn.Parameter(packed, requires_grad=False))

    def _operand(self, name: str) -> NativeMXFP8Weight:
        key = self.grad_key.site(name) if self.grad_key else None

        def gathered_weight() -> NativeMXFP8Weight:
            weight: BlockScaledTensor = getattr(self, name)
            return _GlmMXFP8Weight.from_checkpoint(
                weight.blocks, weight.scales, grad_key=key
            )

        return replace(gathered_weight(), reload=gathered_weight)

    def operands(self) -> tuple[NativeMXFP8Weight, NativeMXFP8Weight]:
        return self._operand("gate_up_proj"), self._operand("down_proj")
