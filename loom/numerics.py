"""Serializable storage, operand and communication formats for a logical weight."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class UnrepresentedDType(ValueError):
    """A provider uses a tensor format outside Loom's numerical schema."""


class DType(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8_BLOCK = "fp8_block"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    NVFP4 = "nvfp4"

    @property
    def is_block_scaled(self) -> bool:
        """Whether the encoded values require separate per-block scales."""
        return self in (DType.FP8_BLOCK, DType.MXFP8, DType.MXFP4, DType.NVFP4)

    def as_torch(self) -> torch.dtype:
        """Return a scalar tensor dtype. Block-scaled formats need values and scales."""
        import torch

        if self not in _SCALAR_DTYPES:
            raise ValueError(
                f"{self} is a block-scaled format with no single torch dtype"
            )
        return getattr(torch, _SCALAR_DTYPES[self])

    @classmethod
    def from_torch(cls, dtype: torch.dtype) -> DType:
        import torch

        for fmt, name in _SCALAR_DTYPES.items():
            if dtype == getattr(torch, name):
                return fmt
        raise UnrepresentedDType(f"no scalar Loom DType for {dtype}")


_SCALAR_DTYPES = {DType.FP32: "float32", DType.FP16: "float16", DType.BF16: "bfloat16"}


@dataclass(frozen=True, kw_only=True)
class ParameterNumerics:
    """Formats for one logical weight or LoRA factor, including optional wire formats.

    Storage describes the compute weight that FSDP and ZeRO-1 gather verbatim.
    Forward and backward describe operand precision inside kernels. Gradient
    describes the local accumulated parameter gradient. Backward all-to-all
    transports activation adjoints. Both levels of sharding share the gradient
    reduce-scatter format.
    A null wire format means the corresponding collective is absent.
    """

    storage: DType = DType.FP32
    master: DType | None = DType.FP32
    forward: DType = DType.BF16
    backward: DType = DType.BF16
    gradient: DType | None = DType.FP32
    forward_all_gather: DType | None = None
    backward_all_to_all: DType | None = None
    gradient_reduce_scatter: DType | None = None
    gradient_all_reduce: DType | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name not in ("storage", "forward", "backward"):
                continue
            try:
                object.__setattr__(self, field.name, DType(value))
            except (ValueError, TypeError) as error:
                raise ValueError(f"invalid {field.name} dtype: {value!r}") from error
        if self.master not in (None, DType.FP32):
            raise ValueError("master weights must be fp32")
        if self.forward_all_gather not in (None, self.storage):
            raise ValueError("forward_all_gather must match compute weight storage")
        if self.gradient is None and (
            self.gradient_reduce_scatter or self.gradient_all_reduce
        ):
            raise ValueError(
                "a parameter gradient collective requires a gradient dtype"
            )

    def to_dict(self) -> dict[str, str | None]:
        config = {}
        for field in fields(self):
            dtype = getattr(self, field.name)
            config[field.name] = None if dtype is None else dtype.value
        return config

    @classmethod
    def from_dict(cls, config: object) -> ParameterNumerics:
        if not isinstance(config, dict):
            raise ValueError("parameter numerics must be a JSON object")
        unknown = config.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(
                f"unknown parameter numerics fields: {', '.join(sorted(unknown))}"
            )
        return cls(**config)
