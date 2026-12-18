"""Hybrid Mistral 5 decoder with three learned residual streams."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora
from loom.numerics import DType

from ..base import _count_expert_rows, run_layer
from ..fp4 import FP4Model
from ..moe import LayerRouting
from .attention import Attention
from .checkpoint import Mistral5Config
from .gdp import GatedDeltaProduct
from .moe import DenseMLP, ShortcutMoE
from .residual import Connection, Readout

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class Layer(nn.Module):
    def __init__(
        self, c: Mistral5Config, pattern: str, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        h = c.hidden_size
        self.attention_connection = Connection()
        self.attention_norm = nn.RMSNorm(h, eps=c.rms_norm_eps)
        self.attention = GatedDeltaProduct(c) if pattern[0] == "M" else Attention(c)
        self.mlp: DenseMLP | ShortcutMoE | None = None
        if len(pattern) == 2:
            self.ffn_connection = Connection()
            self.ffn_norm = nn.RMSNorm(h, eps=c.rms_norm_eps)
            if pattern[1] == "E":
                self.shortcut_moe_reader = Readout()
                self.shortcut_moe_pre_norm = nn.RMSNorm(h, eps=c.rms_norm_eps)
                self.mlp = ShortcutMoE(c, expert_range)
            else:
                self.mlp = DenseMLP(h, c.intermediate_size)

    def forward(
        self,
        streams: Tensor,
        packed: PackedDocuments | None,
        layout: DecoderContext,
        routes: LayerRouting,
    ) -> Tensor:
        x = self.attention_norm(self.attention_connection(streams))
        if isinstance(self.attention, GatedDeltaProduct):
            update = self.attention(x, packed=packed, context_parallel=layout.shard)
        else:
            rows, cp = layout.attention_input(x)
            update = layout.to_contiguous(self.attention(rows, packed, cp))
        mixed = self.attention_connection.write(streams, update)
        if self.mlp is None:
            return mixed

        x = self.ffn_norm(self.ffn_connection(mixed))
        if isinstance(self.mlp, ShortcutMoE):
            # Routing and latent experts read the pre-mixer streams. Only the
            # shared expert consumes the post-mixer readout.
            shortcut = self.shortcut_moe_pre_norm(self.shortcut_moe_reader(streams))
            return self.ffn_connection.write(mixed, *self.mlp(x, shortcut, routes))
        return self.ffn_connection.write(mixed, self.mlp(x))


class Mistral5(FP4Model):
    pad_token_id = 11
    image_token_id = 10
    logits_in_fp32 = True
    lora_attention_targets = tuple(
        f"attention.{name}" for name in ("wq", "wk", "wv", "wo_gate", "wo")
    )
    lora_mlp_targets = (
        "mlp.w1",
        "mlp.w2",
        "mlp.shared_experts.w1",
        "mlp.shared_experts.w2",
        "mlp.routed_expert_down_proj",
        "mlp.routed_expert_up_proj",
    )
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: Mistral5Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.max_seq_len = c.max_position_embeddings
        self.image_feature_width = c.hidden_size
        self._top_k = c.num_experts_per_token
        self.tok_embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, pattern, expert_range) for _, pattern in c.blocks
        )
        self.wide_residual_readout = Readout()
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def expert_precision(self, pretrained: bool) -> dict[str, object]:
        return {
            **super().expert_precision(pretrained),
            "forward_activation_dtype": DType.MXFP8,
        }

    def configure_training(self, config: TrainingConfig) -> None:
        super().configure_training(config)
        for module in self.modules():
            if isinstance(module, GatedDeltaProduct):
                module.recompute_gate = self._save_preactivation is not None
            if isinstance(module, DenseMLP):
                module.save_preactivation = self._save_preactivation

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
                if isinstance(layer.mlp, ShortcutMoE)
            ],
            self.config.num_experts,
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
        layout = contiguous_context(context_parallel)
        x = layout.inject(self.tok_embeddings(layout.to_contiguous(input_ids)), images)
        streams = x.unsqueeze(-2).expand(*x.shape[:-1], 3, x.size(-1)).contiguous()
        for layer in self.decoder_layers():
            streams = run_layer(
                self.checkpointing, layer, streams, packed, layout, LayerRouting()
            )
        return layout.restore(self.norm(self.wide_residual_readout(streams)))

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        from .metrics import flop_count

        return flop_count(self.config, batch)
