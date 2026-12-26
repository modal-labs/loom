"""QuACK GEMM wrappers and shared epilogues."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from cutlass import BFloat16, Float32
from quack.epilogue.frontend import gemm_epilogue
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
        A_idx: Tensor | None = None,
        out_dtype: dtype | None = None,
        out: Tensor | None = None,
        tuned: bool,
    ) -> Tensor: ...
else:
    from quack.gemm_interface import gemm as gemm


def named_gemm(cls: type, name: str) -> type:
    """Override just this launcher's options. QuACK shares its CuTe kernel descriptor."""

    base_kernel = getattr(cls, "kernel")

    def kernel(self: object, *args: object, **kwargs: object) -> object:
        launch = base_kernel(self, *args, **kwargs)
        launch._name_options = replace(
            launch._name_options, name_prefix=name, keep_mangled_name=False
        )
        return launch

    return type(cls.__name__, (cls,), {"kernel": kernel})


def round_bf16[T: (F2, Float32)](x: T) -> T:
    # Hopper epilogues work on scalar lanes, Blackwell on packed FP32 pairs.
    if isinstance(x, Float32):
        return x.to(BFloat16).to(Float32)
    # QuACK declares both lanes as object. In a GEMM epilogue they are CuTe FP32 scalars.
    return F2(x.lo.to(BFloat16).to(Float32), x.hi.to(BFloat16).to(Float32))


@gemm_epilogue()
def bf16_residual(acc: F2, c: F2 | None = None) -> dict[str, F2]:
    # Preserve the BF16 base projection's rounding before the LoRA add.
    return {"D": round_bf16(acc) + c if c is not None else acc}
