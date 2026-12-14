"""Kimi K3 and K3.1 Pro with attention residuals and latent routed experts."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from loom.kernels.attention import AttentionBackend
from loom.kernels.attention.residual import residual_attention
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.context import DecoderContext, contiguous_context
from loom.layers.kda import KDA
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora
from loom.layers.mla import MLA
from loom.layers.moe_config import MoEActivation

from ..base import _count_expert_rows
from ..moe import GatedMLP, LayerRouting, SigmoidRouter
from ..mxfp4 import MXFP4ExpertBank, MXFP4Model
from .checkpoint import KimiConfig

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig


class LatentMoE(nn.Module):
    def __init__(self, c: KimiConfig, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        h, d = c.hidden_size, c.routed_expert_hidden_size
        self.gate = SigmoidRouter(h, c.num_experts, c.num_experts_per_token)
        self.shared_experts = GatedMLP(
            h,
            c.num_shared_experts * c.moe_intermediate_size,
            MoEActivation.SOFTCAPPED_SWIGLU,
        )
        self.routed_expert_down_proj = Linear(h, d, bias=False)
        self.experts = MXFP4ExpertBank(
            d,
            c.moe_intermediate_size,
            c.num_experts,
            expert_range,
            activation=MoEActivation.SOFTCAPPED_SWIGLU,
        )
        self.routed_expert_norm = nn.RMSNorm(d, eps=c.rms_norm_eps)
        self.routed_expert_up_proj = Linear(d, h, bias=False)

    def forward(self, x: Tensor, routes: LayerRouting) -> Tensor:
        rows = x.flatten(0, 1)
        weights, ids = self.gate(rows, routes)
        latent = self.routed_expert_down_proj(rows)
        routed = self.experts(latent, ids, weights)
        update = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return update.view_as(x) + self.shared_experts(x)


def _read(
    blocks: tuple[Tensor, ...], x: Tensor, proj: nn.Linear, norm: nn.RMSNorm
) -> Tensor:
    if not blocks:
        return x
    assert norm.eps is not None
    query = proj.weight.float() * norm.weight.float()
    (out,) = residual_attention(
        (*blocks, x), query, normalize_values=False, scale=1.0, eps=norm.eps
    )
    return out


class Layer(nn.Module):
    def __init__(
        self, c: KimiConfig, index: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        h = c.hidden_size
        self.new_block = index % c.attn_res_block_size == 0
        self.self_attention_res_norm = nn.RMSNorm(h, eps=c.rms_norm_eps)
        self.self_attention_res_proj = nn.Linear(h, 1, bias=False)
        self.input_layernorm = nn.RMSNorm(h, eps=c.rms_norm_eps)
        self.self_attn = (
            MLA(c, index) if index in c.mla_layers else KDA(c, decay_size=128)
        )
        self.mlp_res_norm = nn.RMSNorm(h, eps=c.rms_norm_eps)
        self.mlp_res_proj = nn.Linear(h, 1, bias=False)
        self.post_attention_layernorm = nn.RMSNorm(h, eps=c.rms_norm_eps)
        self.mlp = (
            GatedMLP(h, c.intermediate_size, MoEActivation.SOFTCAPPED_SWIGLU)
            if index == 0
            else None
        )
        self.block_sparse_moe = LatentMoE(c, expert_range) if index else None

    def forward(
        self,
        x: Tensor,
        blocks: tuple[Tensor, ...],
        packed: PackedDocuments | None,
        layout: DecoderContext,
        routes: LayerRouting,
    ) -> Tensor:
        hidden = self.input_layernorm(
            _read(blocks, x, self.self_attention_res_proj, self.self_attention_res_norm)
        )
        if isinstance(self.self_attn, KDA):
            update = self.self_attn(
                hidden,
                packed=packed,
                context_parallel=layout.shard,
                states=routes.recurrent,
            )
        else:
            with layout.attention_input(hidden) as (rows, cp):
                update, routes.attention = self.self_attn(
                    rows, packed, cp, routes.attention
                )
            update = layout.to_contiguous(update)
        if self.new_block:
            blocks = (*blocks, x)
            x = update
        else:
            x = x + update
        hidden = self.post_attention_layernorm(
            _read(blocks, x, self.mlp_res_proj, self.mlp_res_norm)
        )
        if self.mlp is not None:
            return x + self.mlp(hidden)
        assert self.block_sparse_moe is not None
        return x + self.block_sparse_moe(hidden, routes)


class KimiK3(MXFP4Model):
    lora_attention_targets = tuple(
        f"self_attn.{name}"
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
        )
    )
    lora_mlp_targets = tuple(
        f"{path}.{name}_proj"
        for path in ("mlp", "block_sparse_moe.shared_experts")
        for name in ("gate", "up", "down")
    )
    lm_head: Linear | LoRALinear

    def __init__(
        self, c: KimiConfig, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.config = c
        self.attention_backend = (
            AttentionBackend.SPARSE_MLA if c.index_topk else AttentionBackend.FA4
        )
        self.vocab_size = c.vocab_size
        self.pad_token_id = c.pad_token_id
        self.max_seq_len = c.max_position_embeddings
        self._top_k = c.num_experts_per_token
        self.lora_attention_targets += tuple(
            f"layers.{i}.self_attn.g_proj" for i in c.mla_layers
        )
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.output_attn_res_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.output_attn_res_proj = nn.Linear(c.hidden_size, 1, bias=False)
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)
        self.checkpointing = False

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        # Frozen dense weights may still be file-backed. Dynamic adapters
        # stay outside FSDP even with a single reserved adapter.
        device = self.embed_tokens.weight.device
        for module in self.modules():
            if isinstance(module, LoRALinear) and module.weight.device != device:
                for slot in range(len(configs)):
                    factors = module.adapter_for_slot(slot)
                    factors.lora_A.to(device)
                    factors.lora_B.to(device)
        self.attach_expert_lora(configs)

    def configure_training(self, config: TrainingConfig) -> None:
        super().configure_training(config)
        for layer in self.decoder_layers():
            if isinstance(layer.self_attn, KDA):
                layer.self_attn.recompute_gate = self._save_preactivation is not None
            if layer.mlp is not None:
                layer.mlp.save_preactivation = self._save_preactivation
            if layer.block_sparse_moe is not None:
                layer.block_sparse_moe.shared_experts.save_preactivation = (
                    self._save_preactivation
                )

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
                layer.block_sparse_moe.gate
                for layer in self.decoder_layers()
                if layer.block_sparse_moe is not None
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
    ) -> Tensor:
        with contiguous_context(context_parallel) as layout:
            out = self._decode(layout.to_contiguous(input_ids), packed, layout)
            return layout.restore(out)

    def _decode(
        self, input_ids: Tensor, packed: PackedDocuments | None, layout: DecoderContext
    ) -> Tensor:
        x = self.embed_tokens(input_ids)
        blocks = ()
        # Keep residual block boundaries resident since every subsequent
        # attention residual reads them. Other inputs are needed just once
        # for replay. Spill these only for large checkpoint stacks.
        offload = x.is_cuda and x.nbytes * len(self.layers) > 8 * 2**30
        for layer in self.decoder_layers():
            args = (x, blocks, packed, layout, LayerRouting())
            if self.checkpointing and self.training and torch.is_grad_enabled():
                # Non-reentrant checkpoint installs its own inner save hook.
                # The outer hook sees only the top-level tensor input x.
                with (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if offload and not layer.new_block
                    else nullcontext()
                ):
                    update = checkpoint(
                        layer,
                        *args,
                        use_reentrant=False,
                        context_fn=checkpoint_adapter_context,
                    )
            else:
                update = layer(*args)
            if layer.new_block:
                blocks = (*blocks, x)
            x = update
        return self.norm(
            _read(blocks, x, self.output_attn_res_proj, self.output_attn_res_norm)
        )

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        from .metrics import flop_count

        return flop_count(self.config, batch)
