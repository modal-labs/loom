"""GPT-OSS decoder, training backends and expert routing diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Self, cast

import torch
from torch import Tensor, nn
from transformers import GptOssConfig

from loom.flops import FlopBatch, FlopCount
from loom.layers.gqa import RotaryEmbedding
from loom.layers.head import head_flops
from loom.layers.linear import Linear, replay_lora_inputs
from loom.layers.moe import gated_moe_flops
from loom.layers.transformer import PreNormLayer, attention_flops
from loom.train import ActivationCheckpointing, TrainingConfig

from ..base import initialize_decoder, run_layer, tie_decoder_weights
from ..moe import RoutedModel
from ..snapshot import load_decoder_weights
from .dense import GptOssAttention, RMSNorm
from .experts import MLP

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard


class GptOssBackbone(nn.Module):
    def __init__(
        self, config: GptOssConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, dtype=dtype
        )

        def norm() -> RMSNorm:
            return RMSNorm(config, dtype)

        self.layers = cast(
            Sequence[PreNormLayer[MLP]],
            nn.ModuleList(
                PreNormLayer(
                    GptOssAttention(config, i, dtype), MLP(config, dtype), norm
                )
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


class GptOss(RoutedModel):
    lm_head: Linear
    checkpointing: ActivationCheckpointing | None = None

    expert_adapter_format = "loom.gpt_oss_lora.v1"
    lora_attention_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    # GPT-OSS stores all expert weights in two stacked parameters. Its adapter
    # installer attaches the shared-outer factors directly to the expert bank.
    lora_mlp_targets: tuple[str, ...] = ()

    def __init__(
        self, config: GptOssConfig, *, device: torch.device | str, dtype: torch.dtype
    ) -> None:
        super().__init__()
        with torch.device(device):
            self.model = GptOssBackbone(config, torch.device(device), dtype)
            initialize_decoder(self, dtype)
        self._top_k = config.num_experts_per_tok

    @property
    def backbone(self) -> GptOssBackbone:
        return self.model

    def decoder_layers(self) -> Sequence[PreNormLayer[MLP]]:
        return self.model.layers

    tie_weights = tie_decoder_weights
    load_safetensors = load_decoder_weights

    def convert_hf_weight(self, name: str, value: Tensor) -> Tensor:
        # Transformers stores dense experts as [expert, in, out], even for square down_proj.
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            return value.mT
        return value

    def validate_adapter_snapshot(self, experts: set[str], dense: set[str]) -> None:
        layers = range(len(self.decoder_layers()))
        if experts != {f"model.layers.{i}.mlp.experts.expert_lora" for i in layers}:
            raise ValueError(
                "Broad GPT-OSS snapshots require expert adapters in every layer"
            )

        attention = dense - {"lm_head"}
        projections = {name.rsplit(".", 1)[-1] for name in attention}
        if attention != {
            f"model.layers.{i}.self_attn.{target}"
            for i in layers
            for target in self.lora_attention_targets
            if target in projections
        }:
            raise ValueError("Attention LoRA projections must match across all layers")

    def configure_training(self, config: TrainingConfig) -> None:
        banks = self.expert_banks()
        if any(bank.weight_format != banks[0].weight_format for bank in banks):
            raise ValueError("GPT-OSS requires uniform expert storage")
        # CPU reference models may still change dtype after loading.
        self._configure_experts(config, allow_decode=True, lazy_cpu=True)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        if self._sr_key is not None:
            device = self.backbone.embed_tokens.weight.device
            if device.type != "meta":
                self._sr_key.to(device)
        return self

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        bank = self.backbone.layers[0].mlp.experts
        if self.expert_parallel is None and bank.num_experts != bank.total_experts:
            raise ValueError(
                "configure the expert mesh before forwarding a sharded GPT-OSS checkpoint"
            )
        if self.expert_parallel is not None and not self.peer_tokens_per_rank:
            raise RuntimeError("reserve the peer workspace before the first forward")
        replay = (
            self._save_preactivation is not None
            and torch.is_grad_enabled()
            and not (self.checkpointing and self.checkpointing.whole_layer)
        )
        with replay_lora_inputs() if replay else nullcontext():
            if images is not None:
                raise ValueError(
                    f"{type(self).__name__} does not support image features"
                )
            return self.model(input_ids, packed, context_parallel, self.checkpointing)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        """Compose logical layer costs without reading parameters or adapter slots."""
        config = self.backbone.config
        width = config.hidden_size
        count = FlopCount()
        # Frozen embeddings need no gradient. Each first adapted projection
        # starts the backward path through subsequent frozen operators.
        input_grad = batch.train_base
        for block in self.decoder_layers():
            attn = attention_flops(
                batch,
                width=width,
                heads=config.num_attention_heads,
                kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                window=block.self_attn.sliding_window,
                input_grad=input_grad,
            )
            moe = gated_moe_flops(
                batch,
                width=width,
                intermediate=config.intermediate_size,
                experts=config.num_local_experts,
                top_k=block.mlp.router.top_k,
                input_grad=bool(attn.backward),
            )
            count += attn + moe
            input_grad = bool(moe.backward)
        return count + head_flops(batch, width, config.vocab_size, input_grad)

    def expert_precision(self, pretrained: bool) -> dict[str, Any]:
        from .metrics import expert_precision

        return expert_precision(self, pretrained)


def configure_gpt_oss_training(
    model: nn.Module,
    *,
    activation_checkpointing: ActivationCheckpointing
    | None = ActivationCheckpointing.PREACT_MXFP8,
    expert_grad_rounding: str = "stochastic",
) -> None:
    """Configure GPT-OSS expert execution and decoder recomputation."""
    if not isinstance(model, GptOss) or model.backbone.config.model_type != "gpt_oss":
        raise ValueError("expected a GPT-OSS model")
    model.configure_training(
        TrainingConfig(
            activation_checkpointing=activation_checkpointing,
            expert_grad_rounding=expert_grad_rounding,
        )
    )
