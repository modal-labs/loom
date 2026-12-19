"""Dense Muse Glimmer decoder with normalized embeddings and residual branches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.layers.linear import Linear, attach_configured_lora
from loom.numerics import DType

from ..base import Model, run_layer
from ..decoder import Rotary, RotaryEmbedding
from ..moe import GatedMLP
from .attention import Attention, fixed_rms_norm
from .checkpoint import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID
from .metrics import flop_count

if TYPE_CHECKING:
    from transformers import MuseGlimmerTextConfig

    from loom.engine import PackedDocuments
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import ActivationCheckpointing, TrainingConfig


class CenteredRMSNorm(nn.Module):
    """Each residual branch stores the offset from unit gain, before and after."""

    def __init__(self, width: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=dtype))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            from loom.kernels.attention.rms_rope import rms_norm

            return rms_norm(x, self.weight, self.eps, zero_centered=True)
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class Layer(nn.Module):
    def __init__(
        self, c: MuseGlimmerTextConfig, index: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        h = c.hidden_size
        self.self_attn = Attention(c, index, dtype)
        self.mlp = GatedMLP(h, c.intermediate_size, dtype=dtype)
        self.input_layernorm = CenteredRMSNorm(h, c.rms_norm_eps, dtype)
        self.post_attention_layernorm = CenteredRMSNorm(h, c.post_norm_eps, dtype)
        self.pre_feedforward_layernorm = CenteredRMSNorm(h, c.rms_norm_eps, dtype)
        self.post_feedforward_layernorm = CenteredRMSNorm(h, c.post_norm_eps, dtype)

    def forward(
        self,
        x: Tensor,
        tables: Rotary,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        delta = self.self_attn(self.input_layernorm(x), tables, packed, cp)
        x = x + self.post_attention_layernorm(delta)
        return x + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(x))
        )


class TextDecoder(nn.Module):
    def __init__(
        self, config: MuseGlimmerTextConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, dtype=dtype
        )
        self.layers = nn.ModuleList(
            Layer(config, i, dtype) for i in range(config.num_hidden_layers)
        )
        self.rotary_emb = RotaryEmbedding(config, device)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)

    def forward(
        self,
        ids: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        images: ImageBatch | None,
        checkpointing: ActivationCheckpointing | None,
    ) -> Tensor:
        if cp is not None:
            positions = cp.position_ids
        elif packed is not None:
            positions = packed.position_ids
        else:
            positions = torch.arange(ids.size(-1), device=ids.device)[None, :]
        x = self.embed_tokens(ids)
        # Both modalities enter the residual stream normalized. The frozen
        # vision encoder has already applied its own gain-free RMSNorm.
        x = fixed_rms_norm(x, self.config.rms_norm_eps)
        if images is not None:
            x = images.inject(x, zigzag=True)
        tables = self.rotary_emb(x, positions)
        for layer in self.layers:
            x = run_layer(checkpointing, layer, x, tables, packed, cp)
        return self.norm(x)


class MuseGlimmer(Model):
    cp_attention_strategy = "all-gather"
    image_token_id = IMAGE_TOKEN_ID
    vision_projection_names = ("q_proj", "k_proj", "v_proj")
    checkpointing: ActivationCheckpointing | None = None
    lora_attention_targets = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "self_attn.gate_proj",
    )
    lora_mlp_targets = ("mlp.gate_proj", "up_proj", "down_proj")
    lm_head: Linear

    def __init__(
        self,
        config: MuseGlimmerTextConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if (
            config.hidden_activation != "silu"
            or config.attention_dropout
            or config.tie_word_embeddings
        ):
            raise ValueError(
                "Muse Glimmer requires SwiGLU, zero dropout and untied embeddings"
            )
        assert (
            config.rope_parameters is not None and config.layer_rope_theta is not None
        )
        if any(
            t and t != config.rope_parameters["rope_theta"]
            for t in config.layer_rope_theta
        ):
            raise ValueError(
                "Muse Glimmer requires a shared RoPE base across rotary layers"
            )
        self.image_feature_width = config.hidden_size
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings
        self.pad_token_id = config.pad_token_id or 0
        self.logit_scale = config.output_multiplier
        self.logit_softcap = config.final_logit_softcapping
        with torch.device(device):
            self.model = nn.Module()
            self.model.language_model = TextDecoder(config, torch.device(device), dtype)
            self.lm_head = Linear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                dtype=dtype,
                fp32_output=True,
            )
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=config.initializer_range)
            if config.pad_token_id is not None:
                nn.init.zeros_(self.backbone.embed_tokens.weight[config.pad_token_id])

    @property
    def backbone(self) -> TextDecoder:
        return cast(TextDecoder, self.model.language_model)

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.backbone.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def configure_training(self, config: TrainingConfig) -> None:
        if config.parallelism.ep != 1 or config.expert_compute != DType.BF16:
            raise ValueError("Muse Glimmer has no experts and requires EP1")
        policy = self.checkpointing = config.activation_checkpointing
        for layer in self.decoder_layers():
            layer.mlp.save_preactivation = policy.preactivation if policy else None

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        # The multimodal checkpoint looks up token zero for placeholders
        # before inserting the projected features.
        input_ids = input_ids.masked_fill(
            (input_ids == self.image_token_id) | (input_ids == VIDEO_TOKEN_ID), 0
        )
        return self.backbone(
            input_ids, packed, context_parallel, images, self.checkpointing
        )

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        return flop_count(self.backbone.config, batch)
