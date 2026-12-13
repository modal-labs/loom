"""Text decoder for DeepSeek V4.1 Flash LoRA training."""

from __future__ import annotations

from collections.abc import Sequence as LayerSequence
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from loom.kernels.attention import AttentionBackend
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora
from loom.layers.mhc import hc_post, hc_pre, hc_read
from loom.numerics import DType
from loom.train import ActivationCheckpointing

from ..base import _count_expert_rows
from ..moe import RoutedModel
from .attention import Attention, Memory, Sequence
from .checkpoint import DeepseekV41Config
from .engram import Engram
from .moe import MoE

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.lora_config import LoRAConfig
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
            x = self.engram(x, seq.ids, seq.positions, seq.cp)
        # The pre-mix predicted at each sublayer is consumed by the next one.
        hidden, residual, pre, post, mix = self._read(x, pre, "attn")
        update, memory = self.attn(self.attn_norm(hidden), seq, memory, routing)
        x = hc_post(update, residual, post, mix)
        hidden, residual, pre, post, mix = self._read(x, pre, "ffn")
        update = self.ffn(self.ffn_norm(hidden), routing)
        return hc_post(update, residual, post, mix), pre, memory


class DeepseekV41(RoutedModel):
    supports_context_parallel = True
    supports_zigzag_cp = False
    cp_attention_strategy = "all-gather"
    cp_attention_backend: AttentionBackend | None = None
    lora_attention_targets = ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b")
    lora_mlp_targets = ("shared_experts.w1", "shared_experts.w2", "shared_experts.w3")
    lm_head: Linear | LoRALinear
    _compute = DType.MXFP4

    def __init__(
        self, c: DeepseekV41Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.pad_token_id = c.engram_pad_token_id
        self.max_seq_len = c.max_position_embeddings
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)
        self._top_k = c.num_experts_per_tok
        self.checkpointing = False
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

    def validate_adapter_snapshot(self, experts: set[str], dense: set[str]) -> None:
        prefixes = [f"layers.{i}.ffn" for i in range(len(self.layers))]
        if experts != {f"{p}.experts.expert_lora" for p in prefixes} or not {
            f"{p}.shared_experts.w{j}" for p in prefixes for j in (1, 2, 3)
        }.issubset(dense):
            raise ValueError(
                "DeepSeek MLP adapters require all routed and shared experts"
            )

    def configure_context_parallel(
        self, *, backend: AttentionBackend = AttentionBackend.SPARSE_MLA
    ) -> None:
        if backend != AttentionBackend.SPARSE_MLA:
            raise ValueError("DeepSeek V4.1 uses sparse MLA")
        self.cp_attention_backend = backend

    def configure_training(self, config: TrainingConfig) -> None:
        if config.attention not in (AttentionBackend.SPARSE_MLA, AttentionBackend.AUTO):
            raise ValueError("DeepSeek V4.1 uses sparse MLA")
        if config.experts not in ("auto", "cute") or config.expert_compute not in (
            DType.BF16,  # TrainingConfig default for checkpoint-selected arithmetic.
            DType.MXFP4,
        ):
            raise ValueError("DeepSeek V4.1 uses native MXFP4 experts")
        if config.expert_grad_rounding not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        policy = config.activation_checkpointing
        self.checkpointing = policy == ActivationCheckpointing.LAYER
        self._save_preactivation = policy.preactivation if policy else None
        self._expert_backend = "cute"
        if config.expert_grad_rounding == "stochastic":
            from loom.kernels.rounding_rng import SeedGenerator

            rank = dist.get_rank() if dist.is_initialized() else 0
            self.rounding_rng = SeedGenerator(
                torch.initial_seed() ^ rank, self.embed.weight.device
            )
        else:
            self.rounding_rng = None
        for layer in self.decoder_layers():
            layer.ffn.shared_experts.save_preactivation = self._save_preactivation
            layer.ffn.experts.grad_rng = self.rounding_rng
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, object]:
        return {
            **super().expert_precision(backend, pretrained),
            "resident_dtype": DType.MXFP4,
            "forward_arithmetic": DType.MXFP4,
            "input_gradient_arithmetic": DType.MXFP8,
        }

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
    ) -> Tensor:
        seq = Sequence.prepare(input_ids, packed, context_parallel, self.config)
        streams = self.config.hc_mult
        x = self.embed(input_ids).unsqueeze(-2).expand(-1, -1, streams, -1).contiguous()
        pre = x.new_zeros((*input_ids.shape, streams), dtype=torch.float32)
        pre[..., 0] = 1
        memory = None
        for layer in self.decoder_layers():
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x, pre, memory = checkpoint(
                    layer,
                    x,
                    pre,
                    seq,
                    memory,
                    LayerRouting(),
                    use_reentrant=False,
                    context_fn=checkpoint_adapter_context,
                )
            else:
                x, pre, memory = layer(x, pre, seq, memory)
        return self.norm(hc_pre(x, pre))

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        from .metrics import flop_count

        return flop_count(self.config, batch)
