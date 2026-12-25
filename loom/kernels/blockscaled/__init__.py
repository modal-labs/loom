"""One conversion interface for compact weights, dense tensors and native GEMM buffers."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..moe.weights.blockscaled import NativePeerWeight
    from ..moe.weights.fp8_block import FP8BlockWeight
    from ..rounding import RoundingDraws


class MXFP8Buffers(NamedTuple):
    """QuACK layout. A 32×32 cast can share the codes across both orientations."""

    blocks: Tensor
    scales: Tensor
    adjoint_scales: Tensor | None = None

    @staticmethod
    def layout(shape: tuple[int, ...]) -> list[tuple[tuple[int, ...], torch.dtype]]:
        e, n, k = shape if len(shape) == 3 else (1, *shape)
        grid = (e, (n + 127) // 128, (k + 127) // 128, 32, 4, 4)
        return [((e, n, k), torch.float8_e4m3fn), (grid, torch.uint8)]

    @classmethod
    def empty(
        cls, shape: tuple[int, ...], device: torch.device, *, adjoint: bool = False
    ) -> MXFP8Buffers:
        (size, dtype), (grid, _) = cls.layout(shape)
        e, m, k = grid[:3]
        return cls(
            torch.empty(size, device=device, dtype=dtype),
            torch.empty(grid, device=device, dtype=torch.uint8),
            torch.zeros((e, k, m, 32, 4, 4), device=device, dtype=torch.uint8)
            if adjoint
            else None,
        )

    def operand(self) -> BlockScaledOperand:
        from .mxfp8 import operand

        return operand(self.blocks.mT, self.scales, -2)


@torch.no_grad()
def convert[T: Tensor | MXFP8Buffers](
    src: Tensor | NativePeerWeight | FP8BlockWeight,
    dst: T,
    *,
    transpose: bool = False,
    rounding: RoundingDraws | None = None,
    cu: Tensor | None = None,
) -> T:
    """Write into the destination layout without materializing a dense intermediate.

    Compact tensors carry their own scale grids. Native weights keep padded
    GEMM strides and can restrict the transpose to experts with rows in cu.
    """
    if rounding is not None and rounding.seed.device != src.device:
        raise ValueError("rounding draws must be on the input device")
    *batch, n, k = src.shape
    if transpose:
        n, k = k, n
    if isinstance(dst, MXFP8Buffers):
        experts = batch[0] if batch else 1
        if dst.blocks.shape != (experts, n, k) or n % 32 or k % 32:
            raise ValueError("expected matching 32×32 MXFP8 tiles")
        if n % 128 or k % 128 or cu is not None:
            dst.scales.zero_()
        if not isinstance(src, Tensor):
            from ..moe.weights.blockscaled import NativePeerWeight
            from .adjoint import cast

            if not transpose or not isinstance(src, NativePeerWeight):
                raise ValueError("expected an MXFP8 adjoint for a native weight")
            cast(src, dst, cu, rounding)
            return dst
    elif dst.shape != (*batch, n, k):
        raise ValueError("conversion destination has the wrong shape")
    if src.device.type == "cuda":
        from . import cuda as backend
    else:
        from . import cpu as backend

    if isinstance(src, Tensor):
        if src.numel() and not src.is_meta:
            backend.convert(src, dst, transpose, rounding)
    else:
        from ..moe.weights.fp8_block import FP8BlockWeight

        if (
            not isinstance(src, FP8BlockWeight)
            or not isinstance(dst, Tensor)
            or transpose
        ):
            raise ValueError("expected a matching FP8 checkpoint and dense destination")
        # Write separate gate/up projections directly into alternating rows.
        for i, (values, scales) in enumerate(src.projections):
            backend.decode_fp8(values, scales, dst[:, i :: len(src.projections)])
    return dst
