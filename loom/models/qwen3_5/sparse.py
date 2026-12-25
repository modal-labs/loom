"""Qwen hybrid layers with shared and routed experts."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.gated_mlp import mlp_flops
from loom.layers.moe import gated_moe_flops

from ..moe import RoutedModel
from .model import Layer, Qwen3_5, Qwen3_5Backbone
from .moe import SparseMoE

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.train import TrainingConfig


class Qwen3_5Moe(RoutedModel, Qwen3_5):
    def __init__(
        self, config: Qwen3_5MoeTextConfig, expert_range: tuple[int, int] | None = None
    ) -> None:
        layers = nn.ModuleList(
            Layer(config, i, SparseMoE(config, expert_range=expert_range))
            for i in range(config.num_hidden_layers)
        )
        self._init_backbone(Qwen3_5Backbone(config, layers))

    def _moe_blocks(self) -> tuple[SparseMoE, ...]:
        return tuple(m for m in self.modules() if isinstance(m, SparseMoE))

    def _configure_mlp(self, config: TrainingConfig) -> None:
        policy = config.activation_checkpointing
        blocks = self._moe_blocks()
        self._save_preactivation = policy.preactivation if policy else None
        for block in blocks:
            block.shared_expert.save_preactivation = self._save_preactivation
        self._top_k = blocks[0].gate.top_k
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def _mlp_flops(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        c = cast("Qwen3_5MoeTextConfig|Qwen4ExpTextConfig", self.backbone.config)
        routed = gated_moe_flops(
            batch,
            width=c.hidden_size,
            intermediate=c.moe_intermediate_size,
            experts=c.num_experts,
            top_k=c.num_experts_per_tok,
            input_grad=input_grad,
        )
        shared = mlp_flops(
            batch, c.hidden_size, c.shared_expert_intermediate_size, input_grad
        )
        return (
            routed
            + shared
            + batch.gemm(
                batch.tokens,
                c.hidden_size,
                1,
                input_grad=input_grad,
                weight_grad=batch.train_base,
            )
        )
