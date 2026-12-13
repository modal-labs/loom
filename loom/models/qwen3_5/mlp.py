"""SwiGLU feed-forward layer used by dense blocks and shared experts."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.gated_mlp import gated_mlp
from loom.layers.linear import linear_flops
from loom.numerics import DType


class MLPConfig(Protocol):
    hidden_size: int
    hidden_act: str


class MLP(nn.Module):
    def __init__(self, config: MLPConfig, intermediate_size: int) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError("Qwen requires SiLU-gated feed-forward layers")
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.save_preactivation: DType | None = None

    def forward(self, x: Tensor) -> Tensor:
        return gated_mlp(
            x,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
            save_preactivation=self.save_preactivation,
        )


def mlp_flops(batch: FlopBatch, width: int, mid: int, input_grad: bool) -> FlopCount:
    rank = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
    up = linear_flops(batch, width, mid, rank=rank, input_grad=input_grad)
    return (
        up
        + up
        + linear_flops(batch, mid, width, rank=rank, input_grad=bool(up.backward))
    )
