"""Dense Qwen3 decoders with packed attention and per-projection LoRA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from transformers import Qwen3Config

from loom.flops import FlopBatch, FlopCount
from loom.layers.gated_mlp import mlp_flops
from loom.layers.gqa import RotaryEmbedding
from loom.layers.head import head_flops
from loom.layers.linear import Linear, attach_configured_lora
from loom.layers.transformer import PreNormLayer, attention_flops
from loom.numerics import DType

from ..base import Model, initialize_decoder, run_layer, tie_decoder_weights
from ..snapshot import load_decoder_weights
from .dense import MLP, Qwen3Attention, RMSNorm

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import ActivationCheckpointing, TrainingConfig


class Qwen3Backbone(nn.Module):
    def __init__(
        self, config: Qwen3Config, device: torch.device, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, dtype=dtype
        )

        def norm() -> RMSNorm:
            return RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)

        self.layers = cast(
            Sequence[PreNormLayer[MLP]],
            nn.ModuleList(
                PreNormLayer(Qwen3Attention(config, i, dtype), MLP(config, dtype), norm)
                for i in range(config.num_hidden_layers)
            ),
        )
        self.norm = norm()
        self.rotary_emb = RotaryEmbedding(config, device)

    def forward(
        self,
        ids: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        checkpointing: ActivationCheckpointing | None,
    ) -> Tensor:
        if cp is not None:
            positions = cp.position_ids
        elif packed is not None:
            positions = packed.position_ids
        else:
            positions = torch.arange(ids.size(-1), device=ids.device)[None, :]
        x = self.embed_tokens(ids)
        tables = self.rotary_emb(x, positions)
        for layer in self.layers:
            x = run_layer(checkpointing, layer, x, tables, packed, cp)
        return self.norm(x)


class Qwen3(Model):
    lm_head: Linear
    checkpointing: ActivationCheckpointing | None = None

    lora_attention_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")

    def __init__(
        self, config: Qwen3Config, *, device: torch.device | str, dtype: torch.dtype
    ) -> None:
        super().__init__()
        with torch.device(device):
            self.model = Qwen3Backbone(config, torch.device(device), dtype)
            initialize_decoder(self, dtype)

    @property
    def backbone(self) -> Qwen3Backbone:
        return self.model

    def decoder_layers(self) -> Sequence[PreNormLayer[MLP]]:
        return self.model.layers

    tie_weights = tie_decoder_weights
    load_safetensors = load_decoder_weights

    def convert_hf_weight(self, name: str, value: Tensor) -> Tensor:
        # Some Qwen3 releases use BF16 scales. Loom stores these in FP32.
        if name.endswith(".weight_scale_inv") and value.dtype == torch.bfloat16:
            return value.float()
        return value

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        if images is not None:
            raise ValueError(f"{type(self).__name__} does not support image features")
        return self.model(input_ids, packed, context_parallel, self.checkpointing)

    @property
    def fp8(self) -> bool:
        quant = getattr(self.backbone.config, "quantization_config", None)
        return bool(quant and quant.get("quant_method") == "fp8")

    def precision_metrics(
        self, config: TrainingConfig, *, pretrained: bool
    ) -> dict[str, object]:
        dtype = DType.from_torch(self.backbone.embed_tokens.weight.dtype)
        return {"projection_weights": DType.FP8_BLOCK if self.fp8 else dtype}

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def configure_training(self, config: TrainingConfig) -> None:
        if config.parallelism.ep > 1:
            raise ValueError("Dense Qwen3 requires EP1")
        policy = config.activation_checkpointing
        self.checkpointing = policy
        for layer in self.decoder_layers():
            layer.mlp.save_preactivation = policy.preactivation if policy else None

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        config = self.backbone.config
        width, intermediate = config.hidden_size, config.intermediate_size
        input_grad = batch.train_base
        count = FlopCount()
        assert config.layer_types is not None and config.num_key_value_heads is not None
        for layer_type in config.layer_types:
            attn = attention_flops(
                batch,
                width=width,
                heads=config.num_attention_heads,
                kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                window=config.sliding_window
                if layer_type == "sliding_attention"
                else None,
                input_grad=input_grad,
            )
            mlp = mlp_flops(batch, width, intermediate, bool(attn.backward))
            count += attn + mlp
            input_grad = bool(mlp.backward)
        return count + head_flops(batch, width, config.vocab_size, input_grad)
