"""SwiGLU feed-forward layer used by dense blocks and shared experts."""

from __future__ import annotations

from typing import Protocol

from ..moe import GatedMLP


class MLPConfig(Protocol):
    hidden_size: int
    hidden_act: str


class MLP(GatedMLP):
    def __init__(self, config: MLPConfig, intermediate_size: int) -> None:
        if config.hidden_act != "silu":
            raise ValueError("Qwen requires SiLU-gated feed-forward layers")
        super().__init__(config.hidden_size, intermediate_size)
