"""DeepSeek V4.1 Flash decoder with optional frozen image features."""

from __future__ import annotations

from collections.abc import Sequence as LayerSequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from loom.layers.context import SegmentedShard, contiguous_context
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora
from loom.layers.mhc import hc_post, hc_pre, hc_read

from ..base import _count_expert_rows, run_layer
from ..fp4 import FP4Model
from .attention import Attention, Memory, Sequence
from .checkpoint import DeepseekV41Config
from .engram import Engram
from .moe import MoE

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.lora_config import LoRAConfig
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class LayerRouting:
    """Keep discrete choices local to one checkpoint, including repeated backwards."""

    # An opaque object stays shared when FSDP rebuilds input pytrees.
    attention: tuple[Tensor, tuple[Tensor | None, ...]] | None = None
    experts: Tensor | None = None


class Layer(nn.Module):
    def __init__(
        self, c: DeepseekV41Config, index: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.config = c
        self.engram = Engram(c, index) if index in c.engram_layer_ids else None
        self.attn = Attention(c, index)
        self.ffn = MoE(c, expert_range)
        self.attn_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        num = c.hc_mult * (c.hc_mult + 2)
        for name in ("attn", "ffn"):
            for kind, shape in (
                ("fn", (num, c.hc_mult * c.hidden_size)),
                ("base", (num,)),
                ("scale", (3,)),
            ):
                self.register_parameter(
                    f"hc_{name}_{kind}",
                    nn.Parameter(torch.empty(shape, dtype=torch.float32)),
                )

    def _read(
        self, x: Tensor, pre: Tensor, name: str
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        c = self.config
        return hc_read(
            x,
            pre,
            getattr(self, f"hc_{name}_fn"),
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            c.rms_norm_eps,
            c.hc_sinkhorn_iters,
            c.hc_eps,
        )

    def forward(
        self,
        x: Tensor,
        pre: Tensor,
        seq: Sequence,
        memory: Memory | None,
        routing: LayerRouting | None = None,
    ) -> tuple[Tensor, Tensor, Memory | None]:
        if self.engram is not None:
            x = self.engram(x, seq.ids, seq.positions, seq.cp, seq.image_mask)
        # The pre-mix predicted at each sublayer is consumed by the next one.
        hidden, residual, pre, post, mix = self._read(x, pre, "attn")
        update, memory = self.attn(self.attn_norm(hidden), seq, memory, routing)
        x = hc_post(update, residual, post, mix)
        hidden, residual, pre, post, mix = self._read(x, pre, "ffn")
        update = self.ffn(self.ffn_norm(hidden), routing, seq.image_mask)
        return hc_post(update, residual, post, mix), pre, memory


class DeepseekV41(FP4Model):
    lora_attention_targets = ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b")
    lora_mlp_targets = ("shared_experts.w1", "shared_experts.w2", "shared_experts.w3")
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: DeepseekV41Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.image_feature_width = c.hidden_size
        self.image_token_id = c.image_token_id
        self.pad_token_id = c.engram_pad_token_id
        self.max_seq_len = c.max_position_embeddings
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)
        self._top_k = c.num_experts_per_tok
        self.host_parameter_names = tuple(
            f"layers.{i}.engram.embed.{part}"
            for i, layer in enumerate(self.layers)
            if layer.engram is not None
            for part in ("weight", "scale")
        )

    def decoder_layers(self) -> LayerSequence[Layer]:
        return cast(LayerSequence[Layer], self.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        self.attach_expert_lora(configs)
        self.document_lora = len(configs) > 1

    def configure_training(self, config: TrainingConfig) -> None:
        super().configure_training(config)
        for layer in self.decoder_layers():
            layer.ffn.shared_experts.save_preactivation = self._save_preactivation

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
            [layer.ffn.gate for layer in self.decoder_layers()],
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
        # Compression, n-grams and local attention share one sequential layout.
        with contiguous_context(
            context_parallel, per_document=self.document_lora
        ) as layout:
            seq = Sequence.prepare(
                layout.to_contiguous(input_ids),
                packed,
                layout.shard,
                self.config,
                has_images=images is not None,
                per_document=self.document_lora,
            )
            if images is not None and isinstance(layout.shard, SegmentedShard):
                x = layout.to_contiguous(
                    images.inject(self.embed(input_ids), zigzag=True)
                )
            else:
                x = self.embed(seq.ids)
                if images is not None:
                    x = images.inject(x)
            return layout.restore(self._decode(x, seq))

    def _decode(self, x: Tensor, seq: Sequence) -> Tensor:
        input_ids = seq.ids
        streams = self.config.hc_mult
        # A shard with only head adapters must still return gradients through
        # the window and compressed KV exchanges to its CP peers.
        if seq.cp is not None and self.num_adapters > 1 and torch.is_grad_enabled():
            x.requires_grad_()
        x = x.unsqueeze(-2).expand(-1, -1, streams, -1).contiguous()
        pre = x.new_zeros((*input_ids.shape, streams), dtype=torch.float32)
        pre[..., 0] = 1
        memory = None
        for layer in self.decoder_layers():
            x, pre, memory = run_layer(
                self.checkpointing, layer, x, pre, seq, memory, LayerRouting()
            )
        return self.norm(hc_pre(x, pre))

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        from .metrics import flop_count

        return flop_count(self.config, batch)
