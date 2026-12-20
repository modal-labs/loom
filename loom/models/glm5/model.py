"""Shared GLM text decoder with either residual additions or hyper-connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.head import head_flops
from loom.layers.kda import KDA, kda_flops
from loom.layers.linear import Linear, LoRALinear
from loom.layers.mhc import hc_post, hc_read
from loom.layers.mla import MLA, mla_flops
from loom.numerics import DType

from ..base import run_layer
from ..moe import ExpertBank, GatedMLP, LayerRouting, RoutedModel, SharedExpertMoE
from .checkpoint import Glm5Config

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class MoE(SharedExpertMoE):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        h, mid = c.hidden_size, c.moe_intermediate_size
        bank = ExpertBank(h, mid, c.n_routed_experts, expert_range)
        start, stop = bank.expert_range
        bank.gate_up_proj = nn.Parameter(torch.empty(stop - start, 2 * mid, h))
        bank.down_proj = nn.Parameter(torch.empty(stop - start, h, mid))
        bank.activation = c.activation
        super().__init__(bank, c.num_experts_per_tok, c.routed_scaling_factor)


class Layer(nn.Module):
    def __init__(
        self, c: Glm5Config, i: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.config = c
        self.share_indices = c.indexer_types[i] == "shared"
        self.self_attn = (
            KDA(c) if i in c.linear_attn_config.get("kda_layers", ()) else MLA(c, i)
        )
        self.mlp = (
            GatedMLP(c.hidden_size, c.intermediate_size, c.activation)
            if i < c.first_k_dense_replace
            else MoE(c, expert_range)
        )
        self.input_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        if c.hc_mult > 1:
            count = c.hc_mult * (2 + c.hc_mult)
            for name in ("attn", "ffn"):
                self.register_parameter(
                    f"hc_{name}_fn",
                    nn.Parameter(torch.empty(count, c.hidden_size * c.hc_mult)),
                )
                for kind, size in (("base", count), ("scale", 3)):
                    self.register_parameter(
                        f"hc_{name}_{kind}",
                        nn.Parameter(torch.empty(size, dtype=torch.float32)),
                    )

    def _read(
        self, x: Tensor, name: str
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor] | None]:
        c = self.config
        if c.hc_mult == 1:
            return x, None
        hidden, residual, _, post, mix = hc_read(
            x,
            None,
            getattr(self, f"hc_{name}_fn"),
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            c.rms_norm_eps,
            c.hc_sinkhorn_iters,
            c.hc_eps,
        )
        return hidden, (residual, post, mix)

    def forward(
        self,
        x: Tensor,
        packed: PackedDocuments | None,
        layout: DecoderContext,
        routing: LayerRouting,
    ) -> Tensor:
        hidden, hc = self._read(x, "attn")
        hidden = self.input_layernorm(hidden)
        if isinstance(self.self_attn, KDA):
            update = self.self_attn(
                hidden,
                packed=packed,
                context_parallel=layout.shard,
                states=routing.recurrent,
            )
        else:
            rows, cp = layout.attention_input(hidden)
            update, routing.attention = self.self_attn(
                rows, packed, cp, routing.attention
            )
            update = layout.to_contiguous(update)
        x = hc_post(update, *hc) if hc else x + update
        hidden, hc = self._read(x, "ffn")
        hidden = self.post_attention_layernorm(hidden)
        update = (
            self.mlp(hidden, routing) if isinstance(self.mlp, MoE) else self.mlp(hidden)
        )
        return hc_post(update, *hc) if hc else x + update


class Decoder(nn.Module):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)


class Glm5(RoutedModel):
    lora_attention_targets = (
        "self_attn.q_a_proj",
        "self_attn.q_b_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    )
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: Glm5Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.max_seq_len = c.max_position_embeddings
        self.pad_token_id = c.pad_token_id
        self._top_k = c.num_experts_per_tok
        # Preserve the text namespace of Flash's multimodal checkpoint.
        decoder = Decoder(c, expert_range)
        if c.linear_attn_config:
            self.model = nn.Module()
            self.model.language_model = decoder
            self.image_token_id = 154854
            self.image_feature_width = c.hidden_size
        else:
            self.model = decoder
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)

    @property
    def backbone(self) -> Decoder:
        return cast(Decoder, getattr(self.model, "language_model", self.model))

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.backbone.layers)

    def full_finetuning_exclusions(self) -> set[nn.Parameter]:
        # These affect only discrete top-k IDs. The mixture scores still
        # differentiate through the router projection.
        excluded: set[nn.Parameter] = set()
        for layer in self.decoder_layers():
            attn = layer.self_attn
            if isinstance(attn, MLA) and attn.indexer is not None:
                excluded.update(attn.indexer.parameters())
            if isinstance(layer.mlp, MoE):
                excluded.add(layer.mlp.gate.e_score_correction_bias)
        return excluded

    def configure_training(self, config: TrainingConfig) -> None:
        if config.expert_compute != DType.BF16:
            raise ValueError("GLM-5.3 uses BF16 experts")
        policy = config.activation_checkpointing
        self.checkpointing = policy
        self._save_preactivation = policy.preactivation if policy else None
        for module in self.modules():
            if isinstance(module, GatedMLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, KDA):
                module.recompute_gate = self._save_preactivation is not None
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        if not self.config.linear_attn_config:
            if images is not None:
                raise ValueError("Only GLM-5.3-Flash has a vision tower")
            return self._decode(input_ids, packed, DecoderContext(context_parallel))
        layout = contiguous_context(context_parallel)
        out = self._decode(input_ids, packed, layout, images)
        return layout.restore(out)

    def _decode(
        self,
        input_ids: Tensor,
        packed: PackedDocuments | None,
        layout: DecoderContext,
        images: ImageBatch | None = None,
    ) -> Tensor:
        x = layout.inject(
            self.backbone.embed_tokens(layout.to_contiguous(input_ids)), images
        )
        streams = self.config.hc_mult
        if streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, streams, -1).contiguous()
        indices = None
        for layer in self.decoder_layers():
            routing = LayerRouting(indices if layer.share_indices else None)
            x = run_layer(self.checkpointing, layer, x, packed, layout, routing)
            indices = routing.attention
        return self.backbone.norm(x.mean(dim=2) if streams > 1 else x)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c, lora = self.config, batch.lora
        h = c.hidden_size
        attn = lora.rank if lora and lora.train_attn else 0
        grad = batch.train_base
        total = FlopCount()

        def hc(input_grad: bool) -> FlopCount:
            n = c.hc_mult
            if n == 1:
                return FlopCount()
            return batch.gemm(
                batch.tokens,
                n * h,
                n * (n + 2),
                input_grad=input_grad,
                weight_grad=batch.train_base,
            ) + batch.gemm(
                batch.tokens * h, n, n, input_grad=input_grad, weight_grad=False
            )

        for i, layer in enumerate(self.decoder_layers()):
            total += hc(grad)
            if isinstance(layer.self_attn, KDA):
                total += kda_flops(batch, c, grad, attn)
            else:
                total += mla_flops(batch, c, i, grad, attn)
            grad = grad or bool(attn)
            total += hc(grad)
            mlp = layer.mlp.flop_count(batch, grad)
            total += mlp
            grad = bool(mlp.backward)
        return total + head_flops(batch, h, c.vocab_size, grad)
