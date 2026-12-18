"""Per-adapter training targets, aligned with Tinker's train-attn/MLP/unembed options."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    train_attn: bool = True
    train_mlp: bool = True
    train_unembed: bool = True
    alpha: float | None = None
    # False freezes routed experts while train_mlp adapts dense and shared MLPs.
    train_routed_experts: bool = True

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        targets = (self.train_attn, self.train_mlp, self.train_unembed)
        flags = (*targets, self.train_routed_experts)
        if any(type(enabled) is not bool for enabled in flags) or not any(targets):
            raise ValueError("Select at least one LoRA target using boolean flags")
        if not self.train_mlp:
            object.__setattr__(self, "train_routed_experts", False)
        if self.alpha is not None:
            if type(self.alpha) not in (int, float) or not 0 < self.alpha < math.inf:
                raise ValueError("LoRA alpha must be a positive number")
            if self.alpha == self.rank:
                object.__setattr__(self, "alpha", None)

    @property
    def scale(self) -> float:
        """alpha / rank, which each B factor stores so the update stays B @ A."""
        return 1.0 if self.alpha is None else self.alpha / self.rank

    def validate_targets(self, available: set[str]) -> None:
        if self.train_routed_experts and "train_routed_experts" in available:
            # Routed experts alone satisfy train_mlp on models without dense MLPs.
            available = available | {"train_mlp"}
        for field in ("train_attn", "train_mlp", "train_unembed"):
            if getattr(self, field) and field not in available:
                raise ValueError(f"Model has no configured LoRA targets for {field}")
