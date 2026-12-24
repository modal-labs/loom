"""GLM decoders with shared sparse attention, hyper-connections and looped layers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.flops import FlopBatch, FlopCount
from loom.kernels.moe.routing.router import router_projection
from loom.kernels.rounding import model_rounding_key
from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.head import head_flops
from loom.layers.kda import KDA, kda_flops
from loom.layers.linear import Linear, LoRALinear
from loom.layers.mhc import hc_post, hc_read
from loom.layers.mla import MLA, mla_flops
from loom.layers.moe import PartialMix
from loom.numerics import DType

from ..base import run_layer
from ..moe import ExpertBank, GatedMLP, LayerRouting, RoutedModel, SharedExpertMoE
from .checkpoint import Glm5Config
from .packed import MXFP8ExpertBank
from .projections import configure_sampler_projections

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class SamplerRMSNorm(nn.Module):
    def __init__(self, norm: nn.RMSNorm) -> None:
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps

    def forward(
        self, x: Tensor, residual: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        from loom.kernels.sampler_rmsnorm import SamplerNorm

        if (
            x.size(-1) not in (512, 2048, 6144)
            or x.dtype != torch.bfloat16
            or self.weight.dtype != x.dtype
            or self.weight.shape != (x.size(-1),)
            or self.eps is None
            or (
                residual is not None
                and (residual.shape != x.shape or residual.dtype != x.dtype)
            )
        ):
            raise ValueError("Expected matching BF16 GLM-5.4 inputs and norm weight")
        return SamplerNorm.apply(x, self.weight, self.eps, residual)


class _LoopGate(Linear):
    sampler_order = False

    def forward(self, input: Tensor) -> Tensor:
        if self.sampler_order:
            return self._sampler_score(input)
        input = F.rms_norm(input, (input.size(-1),))
        # A single-output BF16 GEMM can change reduction order with pack size.
        assert self.bias is not None
        return (router_projection(input, self.weight) + self.bias.float()).to(
            input.dtype
        )

    def _sampler_score(self, input: Tensor) -> Tensor:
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


class MoE(SharedExpertMoE):
    def __init__(self, c: Glm5Config, expert_range: tuple[int, int] | None) -> None:
        h, mid = c.hidden_size, c.moe_intermediate_size
        bank: ExpertBank
        if c.loop_layers:
            bank = MXFP8ExpertBank(h, mid, c.n_routed_experts, expert_range)
            bank.ceil_mxfp8_scale = c.native_mxfp8
        else:
            bank = ExpertBank(h, mid, c.n_routed_experts, expert_range)
            start, stop = bank.expert_range
            bank.gate_up_proj = nn.Parameter(torch.empty(stop - start, 2 * mid, h))
            bank.down_proj = nn.Parameter(torch.empty(stop - start, h, mid))
        bank.activation = c.activation
        super().__init__(bank, c.num_experts_per_tok, c.routed_scaling_factor)

    def forward(
        self, x: Tensor, routing: LayerRouting, *, repeat: bool = False
    ) -> Tensor:
        if not repeat and not self.gate.sampler_order:
            return super().forward(x, routing)
        assert isinstance(self.experts, MXFP8ExpertBank)
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        shared = self.shared_experts(rows)
        if self.gate.sampler_order:
            mix = PartialMix(shared, self.gate.scale)
            return self.experts(rows, ids, scores, repeat=repeat, mix=mix).view_as(x)
        return (shared + self.experts(rows, ids, scores, repeat=True)).view_as(x)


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
        prefix_kv: Tensor | None = None,
        rotary: Tensor | None = None,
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
            update, routing.attention, kv = self.self_attn.forward_with_kv(
                rows,
                packed,
                cp,
                routing.attention,
                prefix_kv=prefix_kv,
                window=self.config.loop_swa_window if prefix_kv is not None else 0,
                rotary=rotary,
            )
            update = layout.to_contiguous(update)
        if isinstance(self.post_attention_layernorm, SamplerRMSNorm):
            hidden, x = self.post_attention_layernorm(update, x)
        else:
            x = hc_post(update, *hc) if hc else x + update
            hidden, hc = self._read(x, "ffn")
            hidden = self.post_attention_layernorm(hidden)
        update = (
            self.mlp(hidden, routing, repeat=prefix_kv is not None)
            if isinstance(self.mlp, MoE)
            else self.mlp(hidden)
        )
        return (hc_post(update, *hc) if hc else x + update), kv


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
        # Preserve the text namespace of multimodal checkpoints.
        decoder = Decoder(c, expert_range)
        if c.linear_attn_config or c.loop_layers:
            self.model = nn.Module()
            self.model.language_model = decoder
            self.image_token_id = 154854
            self.image_feature_width = c.hidden_size
        else:
            self.model = decoder
        if c.loop_layers:
            self._compute = DType.MXFP8
            if (
                c.loop_prelude_layers + c.loop_layers + c.loop_coda_layers
                != c.num_hidden_layers
            ):
                raise ValueError("GLM loop regions must cover all physical layers")
            for cycle in range(c.loop_cycles):
                self.add_module(
                    f"loop_region_gate_1_{cycle}", _LoopGate(c.hidden_size, 1)
                )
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
        if self._compute == DType.MXFP8:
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
        if config.sampler_tp_size:
            configure_sampler_projections(self, config.sampler_tp_size)
            for path, norm in tuple(self.backbone.named_modules()):
                if isinstance(norm, nn.RMSNorm):
                    self.backbone.set_submodule(path, SamplerRMSNorm(norm))
            for layer in self.decoder_layers():
                if isinstance(layer.mlp, MoE):
                    layer.mlp.gate.sampler_order = True
                if isinstance(layer.self_attn, MLA):
                    layer.self_attn.sampler_order = True
            for cycle in range(self.config.loop_cycles):
                getattr(self, f"loop_region_gate_1_{cycle}").sampler_order = True
        elif isinstance(self.backbone.norm, SamplerRMSNorm):
            raise ValueError("Use a fresh model to turn off sampler arithmetic")
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def expert_precision(self, pretrained: bool) -> dict[str, object]:
        precision = super().expert_precision(pretrained)
        if self._compute == DType.MXFP8:
            precision.update(
                resident_dtype=DType.MXFP8,
                forward_arithmetic=DType.MXFP8,
                forward_activation_dtype=DType.MXFP8,
                input_gradient_arithmetic=DType.MXFP8,
            )
        return precision

    def _regions(self) -> Iterator[tuple[range, int | None]]:
        """Physical layer IDs and optional loop cycle, in execution order."""
        c = self.config
        start = c.loop_prelude_layers
        end = start + c.loop_layers
        if c.loop_layers:
            yield range(start), None
            for cycle in range(c.loop_cycles):
                yield range(start, end), cycle
        yield range(end, c.num_hidden_layers), None

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        layout = (
            contiguous_context(context_parallel)
            if self.config.linear_attn_config
            else DecoderContext(context_parallel)
        )
        x = self.backbone.embed_tokens(layout.to_contiguous(input_ids))
        rotary = None
        if images is not None:
            if self.config.loop_layers:
                from .vision import image_rotary

                x = images.inject(x, zigzag=True)
                rotary = image_rotary(self.config, images.rotary_positions())
            elif self.config.linear_attn_config:
                x = layout.inject(x, images)
            else:
                raise ValueError("GLM-5.3 has no vision tower")
        streams = self.config.hc_mult
        if streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, streams, -1).contiguous()
        layers = self.decoder_layers()
        indices = None
        first: dict[int, tuple[Tensor, Tensor]] = {}
        for region, cycle in self._regions():
            cycle_input = x if cycle is not None else None
            for i in region:
                layer = layers[i]
                if cycle:
                    selection, prefix_kv = first[i]
                else:
                    selection = indices if layer.share_indices else None
                    prefix_kv = None
                routing = LayerRouting(selection)
                x, kv = run_layer(
                    self.checkpointing,
                    layer,
                    x,
                    packed,
                    layout,
                    routing,
                    prefix_kv,
                    rotary,
                )
                if not cycle:
                    indices = routing.attention
                if cycle == 0:
                    # Return the local KV through checkpoint so both cycles
                    # contribute gradients to the same projection and adapters.
                    assert indices is not None and kv is not None
                    first[i] = indices, kv
            if cycle_input is not None:
                gate = getattr(self, f"loop_region_gate_1_{cycle}")
                beta = gate(cycle_input).sigmoid()
                x = cycle_input + beta * (x - cycle_input)
        out = self.backbone.norm(x.mean(dim=2) if streams > 1 else x)
        return layout.restore(out)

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
        for region, cycle in self._regions():
            if cycle is not None:
                total += batch.gemm(
                    batch.tokens, h, 1, input_grad=grad, weight_grad=batch.train_base
                )
            for i in region:
                layer = layers[i]
                total += hc(grad)
                if isinstance(layer.self_attn, KDA):
                    total += kda_flops(batch, c, grad, attn)
                else:
                    total += mla_flops(
                        batch,
                        c,
                        i,
                        grad,
                        attn,
                        window=c.loop_swa_window if cycle else 0,
                    )
                grad = grad or bool(attn)
                total += hc(grad)
                mlp = layer.mlp.flop_count(batch, grad)
                total += mlp
                grad = bool(mlp.backward)
        return total + head_flops(batch, h, c.vocab_size, grad)
