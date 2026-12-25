"""Kimi K2.6 text decoder with dense MLA and routed NVFP4 experts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.head import head_flops
from loom.layers.linear import Linear, LoRALinear
from loom.layers.mla import MLA, mla_flops
from loom.numerics import DType

from ..base import run_layer
from ..blockscaled import configure_fp4_training
from ..moe import ExpertBank, GatedMLP, LayerRouting, RoutedModel, SharedExpertMoE
from .checkpoint import KimiK2Config

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class MoE(SharedExpertMoE):
    def __init__(self, c: KimiK2Config, expert_range: tuple[int, int] | None) -> None:
        h, mid = c.hidden_size, c.moe_intermediate_size
        bank = ExpertBank(
            h, mid, c.n_routed_experts, expert_range, weight_format=DType.NVFP4
        )
        super().__init__(bank, c.num_experts_per_tok, c.routed_scaling_factor)


class Layer(nn.Module):
    def __init__(
        self, c: KimiK2Config, i: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.self_attn = MLA(c, i)
        self.mlp = (
            GatedMLP(c.hidden_size, c.intermediate_size)
            if i < c.first_k_dense_replace
            else MoE(c, expert_range)
        )
        self.input_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(
        self,
        x: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        routing: LayerRouting,
    ) -> Tensor:
        update, _ = self.self_attn(self.input_layernorm(x), packed, cp)
        x = x + update
        hidden = self.post_attention_layernorm(x)
        update = (
            self.mlp(hidden, routing) if isinstance(self.mlp, MoE) else self.mlp(hidden)
        )
        return x + update


class Decoder(nn.Module):
    def __init__(self, c: KimiK2Config, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)


class KimiK2(RoutedModel):
    lora_attention_targets = (
        "self_attn.q_a_proj",
        "self_attn.q_b_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.o_proj",
    )
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: KimiK2Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.image_token_id = 163605
        self.image_feature_width = c.hidden_size
        self.max_seq_len = c.max_position_embeddings
        self.pad_token_id = c.pad_token_id
        self._top_k = c.num_experts_per_tok
        self.model = Decoder(c, expert_range)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.model.layers)

    def configure_training(self, config: TrainingConfig) -> None:
        configure_fp4_training(self, config)

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        x = self.model.embed_tokens(input_ids)
        if images is not None:
            x = images.inject(x, zigzag=True)
        for layer in self.decoder_layers():
            x = run_layer(
                self.checkpointing, layer, x, packed, context_parallel, LayerRouting()
            )
        return self.model.norm(x)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c, lora = self.config, batch.lora
        h = c.hidden_size
        attn = lora.rank if lora and lora.train_attn else 0
        grad = batch.train_base
        total = FlopCount()

        for i, layer in enumerate(self.decoder_layers()):
            total += mla_flops(batch, c, i, grad, attn)
            grad = grad or bool(attn)
            mlp = layer.mlp.flop_count(batch, grad)
            total += mlp
            grad = bool(mlp.backward)
        return total + head_flops(batch, h, c.vocab_size, grad)
