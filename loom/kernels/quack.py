"""QuACK grouped GEMM with tensor output, even for block-scaled inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cutlass import BFloat16, Float32
from quack.epilogue.math import F2

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand
    from torch import Tensor, dtype

    # Only an output block format requests a BlockScaledOperand from QuACK.
    # Loom requests a torch dtype or leaves output precision at the default.
    def gemm(
        a: Tensor | BlockScaledOperand,
        b: Tensor | BlockScaledOperand,
        *,
        cu_seqlens_m: Tensor | None = None,
        cu_seqlens_k: Tensor | None = None,
        out_dtype: dtype | None = None,
        tuned: bool,
    ) -> Tensor: ...
else:
    from quack.gemm_interface import gemm as gemm


def round_bf16[T: (F2, Float32)](x: T) -> T:
    # Hopper epilogues work on scalar lanes, Blackwell on packed FP32 pairs.
    if isinstance(x, Float32):
        return x.to(BFloat16).to(Float32)
    # QuACK declares both lanes as object. In a GEMM epilogue they are CuTe FP32 scalars.
    return F2(x.lo.to(BFloat16).to(Float32), x.hi.to(BFloat16).to(Float32))
