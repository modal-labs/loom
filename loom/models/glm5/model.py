"""Shared GLM text decoder with either residual additions or hyper-connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from loom.flops import FlopBatch, FlopCount
from loom.kernels.attention import AttentionBackend
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.kda import KDA, kda_flops
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora, linear_flops
from loom.layers.mhc import hc_post, hc_read
from loom.layers.mla import MLA, mla_flops
from loom.layers.moe import gated_moe_flops
from loom.numerics import DType
from loom.train import ActivationCheckpointing

from ..base import _count_expert_rows
from ..moe import ExpertBank, GatedMLP, LayerRouting, RoutedModel, SigmoidRouter
from .checkpoint import Glm5Config

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class MoE(nn.Module):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        h, mid = c.hidden_size, c.moe_intermediate_size
        self.gate = SigmoidRouter(
            h, c.n_routed_experts, c.num_experts_per_tok, c.routed_scaling_factor
        )
        self.shared_experts = GatedMLP(h, mid, c.activation)
        bank = ExpertBank(h, mid, c.n_routed_experts, expert_range)
        start, stop = bank.expert_range
        bank.gate_up_proj = nn.Parameter(torch.empty(stop - start, 2 * mid, h))
        bank.down_proj = nn.Parameter(torch.empty(stop - start, h, mid))
        bank.activation = c.activation
        self.experts = bank

    def forward(self, x: Tensor, routing: LayerRouting) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        shared = self.shared_experts(rows)
        return (shared + self.experts(rows, ids, scores)).view_as(x)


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
            with layout.attention_input(hidden) as (rows, cp):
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
    cp_attention_strategy = "all-gather"
    cp_attention_backend: AttentionBackend | None = None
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
        self.checkpointing = False
        # Preserve the text namespace of Flash's multimodal checkpoint.
        decoder = Decoder(c, expert_range)
        if c.linear_attn_config:
            self.model = nn.Module()
            self.model.language_model = decoder
        else:
            self.model = decoder
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)

    @property
    def backbone(self) -> Decoder:
        return cast(Decoder, getattr(self.model, "language_model", self.model))

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.backbone.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        self.attach_expert_lora(configs)

    def configure_context_parallel(
        self, *, backend: AttentionBackend = AttentionBackend.SPARSE_MLA
    ) -> None:
        if backend != AttentionBackend.SPARSE_MLA:
            raise ValueError("GLM-5.3 uses sparse MLA")
        self.cp_attention_backend = backend

    def configure_training(self, config: TrainingConfig) -> None:
        if config.attention not in (AttentionBackend.AUTO, AttentionBackend.SPARSE_MLA):
            raise ValueError("GLM-5.3 uses sparse MLA")
        if config.expert_compute != DType.BF16:
            raise ValueError("GLM-5.3 uses BF16 experts")
        if config.experts not in ("auto", "torch", "cute"):
            raise ValueError(f"Unknown GLM expert backend {config.experts!r}")
        self._expert_backend = config.experts
        policy = config.activation_checkpointing
        self.checkpointing = policy is ActivationCheckpointing.LAYER
        self._save_preactivation = policy.preactivation if policy else None
        for module in self.modules():
            if isinstance(module, GatedMLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, KDA):
                module.recompute_gate = self._save_preactivation is not None
        if config.parallelism.ep == 1:
            self._prepare_experts()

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
    ) -> Tensor:
        if not self.config.linear_attn_config:
            return self._decode(input_ids, packed, DecoderContext(context_parallel))
        with contiguous_context(context_parallel) as layout:
            out = self._decode(layout.to_contiguous(input_ids), packed, layout)
            return layout.restore(out)

    def _decode(
        self, input_ids: Tensor, packed: PackedDocuments | None, layout: DecoderContext
    ) -> Tensor:
        x = self.backbone.embed_tokens(input_ids)
        streams = self.config.hc_mult
        if streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, streams, -1).contiguous()
        indices = None
        for layer in self.decoder_layers():
            routing = LayerRouting(indices if layer.share_indices else None)
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(
                    layer,
                    x,
                    packed,
                    layout,
                    routing,
                    use_reentrant=False,
                    context_fn=checkpoint_adapter_context,
                )
            else:
                x = layer(x, packed, layout, routing)
            indices = routing.attention
        return self.backbone.norm(x.mean(dim=2) if streams > 1 else x)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c, lora = self.config, batch.lora
        h = c.hidden_size
        attn = lora.rank if lora and lora.train_attn else 0
        mlp = lora.rank if lora and lora.train_mlp else 0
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
                weight_grad=False,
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
