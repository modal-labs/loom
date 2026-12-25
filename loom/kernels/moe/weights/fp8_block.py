"""Frozen E4M3 expert weights with an FP32 or E8M0 scale per 128x128 block."""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

from loom.numerics import DType

if TYPE_CHECKING:
    from loom.block_scaled_tensor import BlockScaledTensor


class FP8BlockWeight:
    """Decode FP8 checkpoints with partial 128x128 tiles or paired projections.

    BlockScaledTensor stores complete 128x128 FP8 tiles with FP32 scales.
    Checkpoints may use E8M0 scales or end in a partial tile. GLM also
    stores gate and up separately. Keeping both scale grids intact lets us
    decode directly into alternating BF16 rows without an extra copy.
    """

    format = DType.FP8_BLOCK

    def __init__(self, values: Tensor, weight_scale_inv: Tensor, *up: Tensor) -> None:
        self.parts = (values, weight_scale_inv, *up)
        if len(up) not in (0, 2):
            raise ValueError("expected one or two FP8 projections")
        if values.ndim != 3 or min(values.shape) < 1:
            raise ValueError("expected nonempty expert weights [E,N,K]")
        e, n, k = values.shape
        self.device = values.device
        self.shape = (e, 2 * n if up else n, k)
        self.projections = tuple(batched(self.parts, 2))
        for blocks, scales in self.projections:
            if blocks.dtype != torch.float8_e4m3fn:
                raise ValueError("expected E4M3FN expert weights")
            if blocks.shape != values.shape:
                raise ValueError("expected gate and up weights of equal shape")
            if scales.dtype not in (
                torch.float32,
                torch.float8_e8m0fnu,
            ) or scales.shape != (e, (n + 127) // 128, (k + 127) // 128):
                raise ValueError(
                    "expected one FP32 or E8M0 weight_scale_inv per 128x128 block"
                )
        if any(
            t.device != self.device or t.requires_grad or not t.is_contiguous()
            for t in self.parts
        ):
            raise ValueError(
                "expert tensors must be frozen, contiguous and on one device"
            )

    @classmethod
    def from_gate_up(
        cls,
        gate: FP8BlockWeight | BlockScaledTensor,
        up: FP8BlockWeight | BlockScaledTensor,
    ) -> Self:
        """Pair two separate checkpoints without copying or mixing their scale grids."""
        if gate.format != cls.format or up.format != cls.format:
            raise ValueError("both projections must be block FP8")
        return cls(*gate.parts, *up.parts)

    @property
    def storage_bytes(self) -> int:
        return sum(t.nbytes for t in self.parts)

    def dequantize(self) -> Tensor:
        """Multiply in FP32 using the checkpoint scales and round once to BF16."""
        from ...blockscaled import convert

        return convert(
            self, torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        )
