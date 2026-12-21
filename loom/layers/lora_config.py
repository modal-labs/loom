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
    # None selects all available attention projections by default.
    attn_targets: tuple[str, ...] | None = None
    # False restricts train_mlp to dense/shared layers. True requires routed banks.
    train_routed_experts: bool | None = None

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        targets = (self.train_attn, self.train_mlp, self.train_unembed)
        if any(type(enabled) is not bool for enabled in targets) or not any(targets):
            raise ValueError("Select at least one LoRA target using boolean flags")
        if self.train_routed_experts is not None:
            if type(self.train_routed_experts) is not bool:
                raise ValueError("train_routed_experts must be a boolean or None")
            if self.train_routed_experts and not self.train_mlp:
                raise ValueError("train_routed_experts requires train_mlp")
        if self.alpha is not None:
            if type(self.alpha) not in (int, float) or not 0 < self.alpha < math.inf:
                raise ValueError("LoRA alpha must be a positive number")
            if self.alpha == self.rank:
                object.__setattr__(self, "alpha", None)
        if self.attn_targets is not None:
            names = tuple(self.attn_targets)
            if not (self.train_attn and names) or any(
                type(name) is not str for name in names
            ):
                raise ValueError("attn_targets names projections and needs train_attn")
            object.__setattr__(self, "attn_targets", tuple(sorted(set(names))))

    @property
    def scale(self) -> float:
        """alpha / rank, which each B factor stores so the update stays B @ A."""
        return 1.0 if self.alpha is None else self.alpha / self.rank

    def rank_for(self, target: str, projection: str | None = None) -> int:
        """This adapter's rank on one projection of a target group."""
        if target == "train_routed_experts":
            if self.train_routed_experts is False:
                return 0
            target = "train_mlp"
        if not getattr(self, target):
            return 0
        skipped = target == "train_attn" and self.attn_targets is not None
        return 0 if skipped and projection not in self.attn_targets else self.rank

    def validate_targets(self, available: set[str], attention: set[str]) -> None:
        if unknown := set(self.attn_targets or ()) - attention:
            raise ValueError(f"Model has no attention projections {sorted(unknown)}")
        # Some MoEs have only routed experts and no shared MLP projections.
        if "train_routed_experts" in available and self.rank_for(
            "train_routed_experts"
        ):
            available = available | {"train_mlp"}
        for field in (
            "train_attn",
            "train_mlp",
            "train_unembed",
            "train_routed_experts",
        ):
            if getattr(self, field) and field not in available:
                raise ValueError(f"Model has no configured LoRA targets for {field}")
