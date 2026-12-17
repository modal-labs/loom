"""Logical model work, independent of storage, kernel choice and parallelism.

Count two FLOPs per multiply-add. Exclude recomputation, optimizer updates,
communication, embedding lookups and elementwise operations. The caller supplies
either real or padded document lengths, counting each document once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .layers.lora_config import LoRAConfig


@dataclass(frozen=True)
class FlopCount:
    forward: int = 0
    backward_activation: int = 0
    backward_weight: int = 0

    def __post_init__(self) -> None:
        if any(
            type(n) is not int or n < 0
            for n in (self.forward, self.backward_activation, self.backward_weight)
        ):
            raise ValueError("FLOP counts must be nonnegative integers")

    def __add__(self, other: FlopCount) -> FlopCount:
        return FlopCount(
            self.forward + other.forward,
            self.backward_activation + other.backward_activation,
            self.backward_weight + other.backward_weight,
        )

    @property
    def backward(self) -> int:
        return self.backward_activation + self.backward_weight

    @property
    def total(self) -> int:
        return self.forward + self.backward


@dataclass(frozen=True, kw_only=True)
class FlopBatch:
    """Independent documents with the same training targets.

    With no LoRA, training updates the full base model. Forward-only scoring
    can use either the base or an adapter of any logical rank.
    """

    lengths: tuple[int, ...]
    lora: LoRAConfig | None = None
    forward_only: bool = False
    freeze_experts: bool = False

    def __post_init__(self) -> None:
        if not self.lengths or any(type(n) is not int or n < 2 for n in self.lengths):
            raise ValueError("Expected document lengths of at least two tokens")

    @property
    def tokens(self) -> int:
        return sum(self.lengths)

    @property
    def train_base(self) -> bool:
        return self.lora is None and not self.forward_only

    @property
    def train_experts(self) -> bool:
        return self.train_base and not self.freeze_experts

    def gemm(
        self,
        rows: int,
        inputs: int,
        outputs: int,
        *,
        input_grad: bool,
        weight_grad: bool,
    ) -> FlopCount:
        work = 2 * rows * inputs * outputs
        return FlopCount(
            forward=work,
            backward_activation=work if input_grad and not self.forward_only else 0,
            backward_weight=work if weight_grad and not self.forward_only else 0,
        )


def require_flop_count(model: object) -> Callable[[FlopBatch], FlopCount]:
    """Validate external PyTorch modules before distributed training starts."""
    method = getattr(model, "flop_count", None)
    if not callable(method):
        raise TypeError(
            f"{type(model).__name__} must implement flop_count(batch: FlopBatch) -> FlopCount"
        )
    return method
