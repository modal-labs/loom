"""Kimi K2.6 text decoder with dense MLA and routed NVFP4 experts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from loom.activation_offload import save_layer_input
from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora, linear_flops
from loom.layers.mla import MLA, mla_flops
from loom.layers.moe import gated_moe_flops
from loom.numerics import DType

from ..base import _count_expert_rows, run_layer
from ..fp4 import FP4Model, NVFP4ExpertBank
from ..moe import GatedMLP, LayerRouting, SigmoidRouter
from .checkpoint import KimiK2Config

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard


class MoE(nn.Module):
    def __init__(self, c: KimiK2Config, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        h, mid = c.hidden_size, c.moe_intermediate_size
        self.gate = SigmoidRouter(
            h, c.n_routed_experts, c.num_experts_per_tok, c.routed_scaling_factor
        )
        self.shared_experts = GatedMLP(h, mid)
        self.experts = NVFP4ExpertBank(h, mid, c.n_routed_experts, expert_range)

    def forward(self, x: Tensor, routing: LayerRouting) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        shared = self.shared_experts(rows)
        return (shared + self.experts(rows, ids, scores)).view_as(x)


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
        with save_layer_input(x):
            hidden = self.input_layernorm(x)
        update, _ = self.self_attn(hidden, packed, cp)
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


class KimiK2(FP4Model):
    _compute = DType.NVFP4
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

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        self.attach_expert_lora(configs)

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        return _count_expert_rows(
            self,
            input_ids,
            [
                layer.mlp.gate
                for layer in self.decoder_layers()
                if isinstance(layer.mlp, MoE)
            ],
            self.config.n_routed_experts,
            indices_slot=1,
            packed=packed,
            context_parallel=context_parallel,
        )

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
        mlp = lora.rank if lora and lora.train_mlp else 0
        grad = batch.train_base
        total = FlopCount()

        for i in range(c.num_hidden_layers):
            total += mla_flops(batch, c, i, grad, attn)
            grad = grad or bool(attn)
            mid = c.intermediate_size
            if i >= c.first_k_dense_replace:
                mid = c.moe_intermediate_size
                total += gated_moe_flops(
                    batch,
                    width=h,
                    intermediate=mid,
                    experts=c.n_routed_experts,
                    top_k=c.num_experts_per_tok,
                    input_grad=grad,
                )
            up = linear_flops(batch, h, mid, input_grad=grad, rank=mlp)
            grad = grad or bool(mlp)
            total += up + up + linear_flops(batch, mid, h, input_grad=grad, rank=mlp)
        return total + linear_flops(
            batch,
            h,
            c.vocab_size,
            input_grad=grad,
            rows=batch.tokens - len(batch.lengths),
            rank=lora.rank if lora and lora.train_unembed else 0,
        )
