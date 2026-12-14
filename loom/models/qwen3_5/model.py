"""Qwen hybrid training with optional frozen image features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.context import contiguous_context
from loom.layers.gated_delta import GatedDeltaNet, gated_delta_flops
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora, linear_flops
from loom.numerics import DType

from ..base import Model, run_layer
from .attention import Attention, RMSNorm, gated_attention_flops, rotary_tables
from .checkpoint import IMAGE_TOKEN_ID
from .mlp import MLP, mlp_flops

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.layers.context import DecoderContext
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import ActivationCheckpointing, TrainingConfig

    type Config = Qwen3_5TextConfig | Qwen3_5MoeTextConfig | Qwen4ExpTextConfig


@dataclass(frozen=True, slots=True)
class SequenceInputs:
    ids: Tensor
    positions: Tensor
    packed: PackedDocuments | None
    layout: DecoderContext
    rotary: tuple[Tensor, Tensor]

    def attend(self, attention: Attention, x: Tensor) -> Tensor:
        with self.layout.attention_input(x) as (rows, cp):
            update = attention(rows, self.rotary, self.packed, cp)
        return self.layout.to_contiguous(update)


class Layer(nn.Module):
    def __init__(
        self,
        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig,
        index: int,
        mlp: nn.Module,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        assert config.layer_types is not None
        if config.layer_types[index] == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = Attention(config)
        self.mlp = mlp

    def forward(self, hidden: Tensor, inputs: SequenceInputs) -> Tensor:
        x = self.input_layernorm(hidden)
        if hasattr(self, "linear_attn"):
            delta = self.linear_attn(
                x, packed=inputs.packed, context_parallel=inputs.layout.shard
            )
        else:
            delta = inputs.attend(self.self_attn, x)
        hidden = hidden + delta
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Decoder(nn.Module):
    def __init__(self, config: Config, layers: nn.ModuleList) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = layers
        self.checkpointing: ActivationCheckpointing | None = None

        rope = config.rope_parameters
        assert rope is not None and rope["partial_rotary_factor"] and rope["rope_theta"]
        self.rotary_dim = int(config.head_dim * rope["partial_rotary_factor"])
        self.theta = rope["rope_theta"]

    def embed(self, ids: Tensor) -> Tensor:
        return self.embed_tokens(ids)

    def finish(self, hidden: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(
        self,
        ids: Tensor,
        positions: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        # Keep the residual stream in document order. Only full attention
        # uses the original zigzag positions and token ownership.
        with contiguous_context(cp) as layout:
            ids = layout.to_contiguous(ids)
            hidden = self.embed(ids)
            # Image rows follow the contiguous recurrent stream. Rotary
            # positions follow the zigzag stream restored by attend().
            if images is not None:
                hidden.view(-1, hidden.size(-1)).index_copy_(
                    0, images.indices, images.features.to(hidden.dtype)
                )
            rotary = rotary_tables(
                images.position_ids if images is not None else positions,
                self.rotary_dim,
                self.theta,
                hidden.dtype,
            )
            local = layout.shard.position_ids if layout.shard is not None else positions
            inputs = SequenceInputs(ids, local, packed, layout, rotary)
            for layer in self.layers:
                hidden = run_layer(self.checkpointing, layer, hidden, inputs)
            return layout.restore(self.finish(hidden))


class TextDecoder(Decoder):
    def __init__(
        self, config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig, layers: nn.ModuleList
    ) -> None:
        super().__init__(config, layers)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def finish(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class Qwen3_5(Model):
    lm_head: nn.Linear | LoRALinear
    cp_attention_strategy = "all-gather"
    lora_attention_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    )
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, decoder: Decoder) -> None:
        super().__init__()
        c = decoder.config
        self.model = nn.Module()
        self.model.add_module("language_model", decoder)
        self.image_feature_width = (
            c.hidden_size if isinstance(decoder, TextDecoder) else None
        )
        self.image_token_id = (
            IMAGE_TOKEN_ID if isinstance(decoder, TextDecoder) else None
        )
        self.vocab_size = c.vocab_size
        self.max_seq_len = c.max_position_embeddings
        self.pad_token_id = c.pad_token_id if c.pad_token_id is not None else 248044
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = decoder.embed_tokens.weight

    @classmethod
    def dense(cls, config: Qwen3_5TextConfig) -> Qwen3_5:
        layers = nn.ModuleList(
            Layer(config, i, MLP(config, config.intermediate_size))
            for i in range(config.num_hidden_layers)
        )
        return cls(TextDecoder(config, layers))

    @property
    def backbone(self) -> Decoder:
        return cast(Decoder, self.model.language_model)

    def checkpoint_parts(self, device: torch.device) -> dict[str, dict[str, Tensor]]:
        """Map each split parameter to its checkpoint keys and destination views."""
        return {}

    def decoder_layers(self) -> Sequence[nn.Module]:
        return list(self.backbone.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def configure_training(self, config: TrainingConfig) -> None:
        policy = config.activation_checkpointing
        self.backbone.checkpointing = policy
        replay = policy is not None and not policy.whole_layer
        for module in self.backbone.modules():
            if isinstance(module, GatedDeltaNet):
                module.recompute_gate = replay
        self._configure_mlp(config)

    def _configure_mlp(self, config: TrainingConfig) -> None:
        if (
            config.parallelism.ep != 1
            or config.expert_compute != DType.BF16
            or config.experts not in ("auto", "eager")
        ):
            raise ValueError("Dense Qwen has no experts and requires EP1")
        policy = config.activation_checkpointing
        for layer in self.backbone.layers:
            assert isinstance(layer.mlp, MLP)
            layer.mlp.save_preactivation = policy.preactivation if policy else None

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        return self.forward_hidden_with_images(
            input_ids, None, packed=packed, context_parallel=context_parallel
        )

    def forward_hidden_with_images(
        self,
        input_ids: Tensor,
        images: ImageBatch | None,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        if images is not None and self.image_feature_width is None:
            raise ValueError("This decoder does not support image features")
        if context_parallel is not None:
            positions = context_parallel.position_ids
        elif packed is not None:
            if input_ids.shape != (1, sum(packed.physical_lengths)):
                raise ValueError("Packed documents must cover one input row")
            positions = packed.position_ids
        else:
            positions = torch.arange(
                input_ids.size(1), device=input_ids.device
            ).expand_as(input_ids)
        return self.backbone(input_ids, positions, packed, context_parallel, images)

    def _mlp_flops(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        c = cast("Qwen3_5TextConfig", self.backbone.config)
        return mlp_flops(batch, c.hidden_size, c.intermediate_size, input_grad)

    def _gdn_rank(self, batch: FlopBatch) -> int:
        if "in_proj_qkv" not in self.lora_attention_targets:
            return 0
        return batch.lora.rank if batch.lora and batch.lora.train_attn else 0

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c = self.backbone.config
        gdn_rank = self._gdn_rank(batch)
        count = FlopCount()
        grad = batch.train_base
        assert c.layer_types is not None
        for kind in c.layer_types:
            attn = (
                gated_delta_flops(
                    batch,
                    c,
                    grad,
                    gdn_rank,
                    adapt_gates="in_proj_a" in self.lora_attention_targets,
                )
                if kind == "linear_attention"
                else self._attention_flops(batch, grad)
            )
            mlp = self._mlp_flops(batch, bool(attn.backward))
            count += attn + mlp
            grad = bool(mlp.backward)
        return count + linear_flops(
            batch,
            c.hidden_size,
            c.vocab_size,
            rows=batch.tokens - len(batch.lengths),
            input_grad=grad,
            rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
        )

    def _attention_flops(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        return gated_attention_flops(self.backbone.config, batch, input_grad)
