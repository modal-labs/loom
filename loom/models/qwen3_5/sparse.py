"""Qwen hybrid layers with shared and routed experts."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import attach_configured_lora
from loom.layers.moe import gated_moe_flops

from .mlp import mlp_flops
from .model import Layer, Qwen3_5, TextDecoder
from .moe import SparseMoE, SparseMoESupport

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.layers.lora_config import LoRAConfig
    from loom.train import TrainingConfig


class Qwen3_5Moe(SparseMoESupport, Qwen3_5):
    @classmethod
    def sparse(
        cls, config: Qwen3_5MoeTextConfig, expert_range: tuple[int, int] | None
    ) -> Qwen3_5Moe:
        layers = nn.ModuleList(
            Layer(config, i, SparseMoE(config, expert_range=expert_range))
            for i in range(config.num_hidden_layers)
        )
        return cls(TextDecoder(config, layers))

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        self.attach_expert_lora(configs)

    def _configure_mlp(self, config: TrainingConfig) -> None:
        self.configure_moe(config)

    def _mlp_flops(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        c = cast("Qwen3_5MoeTextConfig|Qwen4ExpTextConfig", self.backbone.config)
        routed = gated_moe_flops(
            batch,
            width=c.hidden_size,
            intermediate=c.moe_intermediate_size,
            experts=c.num_experts,
            top_k=c.num_experts_per_tok,
            shared_outer=self.experts_shared_outer_loras,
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
