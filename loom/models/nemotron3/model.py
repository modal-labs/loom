"""Nemotron 3 text backbones with interleaved Mamba-2, attention and MLP blocks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.attention.cp_attention import context_parallel_attention
from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.linear import (
    Linear,
    LoRALinear,
    attach_configured_lora,
    project_lora_qkv,
)
from loom.numerics import DType

from ..base import _count_expert_rows, run_layer
from ..moe import LayerRouting, RoutedModel
from .checkpoint import Nemotron3Config
from .mamba import Mamba2
from .moe import MLP, MoE, expert_plan

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.lora_config import LoRAConfig
    from loom.layers.moe import MoEWorkspace
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class RMSNorm(nn.RMSNorm):
    def forward(self, x: Tensor) -> Tensor:
        # NVIDIA multiplies the gain in FP32 before rounding the normalized value.
        return F.rms_norm(
            x.float(), self.normalized_shape, self.weight.float(), self.eps
        ).to(x.dtype)


class Attention(nn.Module):
    """Causal GQA. These backbones use no positional embedding in attention."""

    def __init__(self, c: Nemotron3Config) -> None:
        super().__init__()
        h, d = c.hidden_size, c.head_dim
        self.head_dim = d
        self.q_proj = Linear(h, c.num_attention_heads * d, bias=False)
        self.k_proj = Linear(h, c.num_key_value_heads * d, bias=False)
        self.v_proj = Linear(h, c.num_key_value_heads * d, bias=False)
        self.o_proj = Linear(c.num_attention_heads * d, h, bias=False)

    def forward(
        self, x: Tensor, packed: PackedDocuments | None, cp: ContextShard | None
    ) -> Tensor:
        q, k, v = (
            a.unflatten(-1, (-1, self.head_dim))
            for a in project_lora_qkv(x, (self.q_proj, self.k_proj, self.v_proj))
        )
        docs = cp.packed if cp else packed
        if x.device.type == "cpu" and (cp is None or cp.group.size() == 1):
            # Keep a CPU reference for small checkpoints and numerical tests.
            lengths = docs.physical_lengths if docs else (x.size(1),)
            out = torch.cat(
                [
                    F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        is_causal=True,
                        enable_gqa=True,
                    ).transpose(1, 2)
                    for query, key, value in zip(
                        q.split(lengths, 1),
                        k.split(lengths, 1),
                        v.split(lengths, 1),
                        strict=True,
                    )
                ],
                dim=1,
            )
        else:
            out = context_parallel_attention(
                q, k, v, packed=docs, group=cp.group if cp else None
            )
        return self.o_proj(out.flatten(-2))


class Layer(nn.Module):
    def __init__(
        self, c: Nemotron3Config, kind: str, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(c.hidden_size, eps=c.layer_norm_epsilon)
        self.mixer: Mamba2 | Attention | MLP | MoE
        if kind == "mamba":
            self.mixer = Mamba2(c)
        elif kind == "attention":
            self.mixer = Attention(c)
        elif kind == "mlp":
            self.mixer = MLP(c.hidden_size, c.intermediate_size)
        elif kind == "moe":
            self.mixer = MoE(c, expert_range)
        else:
            raise ValueError(f"Unknown Nemotron block type {kind!r}")

    def forward(
        self,
        hidden: Tensor,
        packed: PackedDocuments | None,
        layout: DecoderContext,
        routing: LayerRouting,
    ) -> Tensor:
        x = self.norm(hidden)
        if isinstance(self.mixer, Mamba2):
            update = self.mixer(x, packed=packed, context_parallel=layout.shard)
        elif isinstance(self.mixer, Attention):
            with layout.attention_input(x) as (rows, cp):
                update = self.mixer(rows, packed, cp)
            update = layout.to_contiguous(update)
        elif isinstance(self.mixer, MoE):
            update = self.mixer(x, routing)
        else:
            update = self.mixer(x)
        return hidden + update


class Backbone(nn.Module):
    def __init__(
        self, c: Nemotron3Config, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, kind, expert_range) for kind in c.layers_block_type
        )
        self.norm_f = RMSNorm(c.hidden_size, eps=c.layer_norm_epsilon)


class Nemotron3(RoutedModel):
    cp_attention_strategy = "all-gather"
    # Two-projection snapshots must never load into a gated expert bank.
    expert_adapter_format = "loom.expert_lora.ungated.v1"
    lora_attention_targets = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj",
        "out_proj",
    )
    lora_mlp_targets = ("up_proj", "down_proj", "fc1_latent_proj", "fc2_latent_proj")
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: Nemotron3Config, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size, self.max_seq_len, self.pad_token_id = (
            c.vocab_size,
            c.max_position_embeddings,
            c.pad_token_id,
        )
        self._top_k = c.num_experts_per_tok
        self.backbone = Backbone(c, expert_range)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.backbone.layers)

    def precision_metrics(
        self, config: TrainingConfig, *, pretrained: bool
    ) -> dict[str, object]:
        if not self.expert_banks():
            return {}
        return super().precision_metrics(config, pretrained=pretrained)

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, object]:
        banks = self.expert_banks()
        if not banks:
            return {}
        dtype = DType.from_torch(banks[0].down_proj.dtype)
        return {
            "resident_dtype": dtype,
            "forward_arithmetic": dtype,
            "input_gradient_arithmetic": dtype,
            "experts_per_rank": banks[0].num_experts,
            "expert_projection_weight_gradients": banks[0].down_proj.requires_grad,
        }

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        # FSDP may stage the frozen decoder on CPU. Initialize every adapter on
        # the training device, including the slots the local reducer manages.
        attach_configured_lora(
            self,
            configs,
            expert_bank=bool(self.expert_banks()),
            adapter_device=self.backbone.embeddings.weight.device,
        )
        self.attach_expert_lora(configs)

    def _prepare_experts(self, peer: MoEWorkspace | None = None) -> None:
        banks = self.expert_banks()
        plan = expert_plan(
            banks[0].down_proj.device,
            group=self.expert_parallel.group if self.expert_parallel else None,
            backend=self._expert_backend,
            save_preactivation=self._save_preactivation,
            peer=peer,
        )
        for bank in banks:
            bank.moe_plan = plan

    def configure_training(self, config: TrainingConfig) -> None:
        if config.expert_compute != DType.BF16:
            raise ValueError("Nemotron 3 uses BF16 expert arithmetic")
        if config.experts not in {"auto", "cute", "torch", "grouped", "eager"}:
            raise ValueError(f"Unknown Nemotron 3 expert backend {config.experts!r}")
        policy = config.activation_checkpointing
        self.checkpointing = policy
        self._save_preactivation = policy.preactivation if policy else None
        for module in self.backbone.modules():
            if isinstance(module, Mamba2):
                module.recompute_gate = self._save_preactivation is not None
            elif isinstance(module, MLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, MoE):
                module.recompute_experts = (
                    self._save_preactivation is not None
                    and self.config.moe_latent_size is not None
                )
        if self.config.n_routed_experts:
            self._expert_backend = {"grouped": "torch", "eager": "torch"}.get(
                config.experts, config.experts
            )
            if config.parallelism.ep == 1:
                self._prepare_experts()
        elif config.parallelism.ep != 1 or config.experts not in {"auto", "eager"}:
            raise ValueError("Dense Nemotron 3 requires EP1 and no expert kernels")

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
                layer.mixer.gate
                for layer in self.decoder_layers()
                if isinstance(layer.mixer, MoE)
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
        if packed is not None and input_ids.shape != (1, sum(packed.physical_lengths)):
            raise ValueError("Packed documents must cover one input row")
        with contiguous_context(context_parallel) as layout:
            hidden = self.backbone.embeddings(layout.to_contiguous(input_ids))
            for layer in self.decoder_layers():
                hidden = run_layer(
                    self.checkpointing, layer, hidden, packed, layout, LayerRouting()
                )
            return layout.restore(self.backbone.norm_f(hidden))

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        from .metrics import flop_count

        return flop_count(self.config, batch)
