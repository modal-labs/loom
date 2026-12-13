"""Per-adapter training targets, aligned with Tinker's train-attn/MLP/unembed options."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    train_attn: bool = True
    train_mlp: bool = True
    train_unembed: bool = True

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        targets = (self.train_attn, self.train_mlp, self.train_unembed)
        if any(type(enabled) is not bool for enabled in targets) or not any(targets):
            raise ValueError("Select at least one LoRA target using boolean flags")

    def validate_targets(self, available: set[str]) -> None:
        for field in ("train_attn", "train_mlp", "train_unembed"):
            if getattr(self, field) and field not in available:
                raise ValueError(f"Model has no configured LoRA targets for {field}")
