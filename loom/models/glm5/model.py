"""Shared GLM text decoder with either residual additions or hyper-connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.flops import FlopBatch, FlopCount
from loom.kernels.rounding import model_rounding_key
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
from .experts import MXFP8ExpertBank

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class MoE(SharedExpertMoE):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        h, mid = c.hidden_size, c.moe_intermediate_size
        if c.loop:
            bank = MXFP8ExpertBank(h, mid, c.n_routed_experts, expert_range)
        else:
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
        prefix: tuple[Tensor, int] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        kv = None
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
            if self.config.loop:
                update, routing.attention, kv = self.self_attn(
                    rows, packed, cp, routing.attention, prefix=prefix, return_kv=True
                )
            else:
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
        return (hc_post(update, *hc) if hc else x + update), kv


class DampGate(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        assert self.bias is not None
        if input.is_cuda and input.dtype == torch.bfloat16:
            # PyTorch changes the row reduction order for small decode batches.
            rows = input.reshape(-1, input.size(-1))
            x = F.pad(rows, (0, 0, 0, 16 - len(rows))) if len(rows) < 16 else rows
            z = x.float()
            inv = torch.rsqrt(
                z.square().mean(-1, keepdim=True) + torch.finfo(z.dtype).eps
            )
            norm = (z * inv).to(x.dtype)
            scores = (norm.float() * self.weight.float()).sum(-1, keepdim=True)
            result = (scores + self.bias.float()).to(x.dtype)
            return result[: len(rows)].view(*input.shape[:-1], 1)
        norm = F.rms_norm(input, (input.size(-1),))
        return (F.linear(norm.float(), self.weight.float()) + self.bias.float()).to(
            input.dtype
        )


class Decoder(nn.Module):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        if c.loop:
            self.loop_damp_gates = nn.ModuleList(
                DampGate(c.hidden_size, 1) for _ in range(2)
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
        if c.loop:
            self._compute = DType.MXFP8
        # Preserve the text namespace of multimodal checkpoints.
        decoder = Decoder(c, expert_range)
        if c.linear_attn_config or c.loop:
            self.model = nn.Module()
            self.model.language_model = decoder
        else:
            self.model = decoder
        if c.linear_attn_config:
            self.image_token_id = 154854
            self.image_feature_width = c.hidden_size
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
        policy = config.activation_checkpointing
        self.checkpointing = policy
        self._save_preactivation = policy.preactivation if policy else None
        for module in self.modules():
            if isinstance(module, GatedMLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, KDA):
                module.recompute_gate = self._save_preactivation is not None
        if self.config.loop:
            if config.expert_grad_rounding not in ("nearest", "stochastic"):
                raise ValueError(
                    "Expected nearest or stochastic expert gradient rounding"
                )
            key = (
                model_rounding_key(self)
                if config.expert_grad_rounding == "stochastic"
                else None
            )
            for i, bank in enumerate(self.expert_banks()):
                bank.grad_key = key.site(f"experts.{i}") if key else None
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def expert_precision(self, pretrained: bool) -> dict[str, object]:
        info = super().expert_precision(pretrained)
        if self.config.loop:
            info.update(
                resident_dtype=DType.MXFP8,
                forward_arithmetic=DType.MXFP8,
                input_gradient_arithmetic=DType.MXFP8,
            )
        return info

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
        layers = self.decoder_layers()
        first_pass: dict[int, tuple[Tensor, Tensor]] = {}
        for group, cycle in self.config.layer_groups:
            residual = x
            for i in group:
                layer = layers[i]
                prefix = None
                if cycle == 1:
                    assert self.config.loop is not None
                    kv, selected = first_pass.pop(i)
                    prefix = (kv, self.config.loop.window)
                else:
                    selected = indices if layer.share_indices else None
                routing = LayerRouting(selected)
                x, local_kv = run_layer(
                    self.checkpointing, layer, x, packed, layout, routing, prefix
                )
                if cycle != 1:
                    indices = routing.attention
                if cycle == 0:
                    assert local_kv is not None and indices is not None
                    first_pass[i] = local_kv, indices
            if cycle is not None:
                gate = self.backbone.loop_damp_gates[cycle]
                beta = gate(residual).sigmoid()
                x = residual + beta * (x - residual)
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

        layers = self.decoder_layers()
        for group, cycle in c.layer_groups:
            if cycle is not None:
                total += batch.gemm(
                    batch.tokens, h, 1, input_grad=grad, weight_grad=batch.train_base
                )
            for i in group:
                layer = layers[i]
                total += hc(grad)
                if isinstance(layer.self_attn, KDA):
                    total += kda_flops(batch, c, grad, attn)
                else:
                    window = c.loop.window if c.loop and cycle == 1 else 0
                    total += mla_flops(batch, c, i, grad, attn, extra_window=window)
                grad = grad or bool(attn)
                total += hc(grad)
                mlp = layer.mlp.flop_count(batch, grad)
                total += mlp
                grad = bool(mlp.backward)
        return total + head_flops(batch, h, c.vocab_size, grad)
