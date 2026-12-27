"""Ergo decoder with gated FP32 residuals and individually normalized experts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.flops import FlopBatch, FlopCount
from loom.kernels.activation.relu2 import relu2
from loom.layers.gqa import Attention, Rotary
from loom.layers.head import head_flops
from loom.layers.linear import (
    Linear,
    LoRALinear,
    bf16_adapters,
    linear_flops,
    project_attention_qkv,
)
from loom.layers.moe import gated_moe_flops
from loom.layers.moe_config import MoEActivation
from loom.layers.transformer import attention_flops
from loom.numerics import DType

from ..base import run_layer
from ..blockscaled import configure_fp4_training
from ..moe import ExpertBank, LayerRouting, RoutedModel, SigmoidRouter
from .checkpoint import ErgoConfig

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loom.layers.context import TokenLayout
    from loom.multimodal import ImageBatch
    from loom.train import TrainingConfig


def _norm(c: ErgoConfig, dim: int | None = None) -> nn.RMSNorm:
    return nn.RMSNorm(dim or c.hidden_size, eps=c.rms_norm_eps, dtype=torch.float32)


class ErgoAttention(Attention):
    def __init__(self, c: ErgoConfig, i: int) -> None:
        super().__init__(cast("PretrainedConfig", c), i, torch.get_default_dtype())
        self.q_norm = _norm(c, c.head_dim)
        self.k_norm = _norm(c, c.head_dim)

    def project(self, x: Tensor, tables: Rotary) -> tuple[Tensor, Tensor, Tensor]:
        def normalize(t: Tensor, norm: nn.RMSNorm) -> Tensor:
            y = norm(t.float()).to(t.dtype)
            if self.sliding_window is None:
                return y
            # Only local layers rotate, pairing adjacent head channels.
            cos, sin = tables
            a, b = y.float().unflatten(-1, (-1, 2)).unbind(-1)
            return (
                torch.stack((a * cos - b * sin, b * cos + a * sin), -1)
                .flatten(-2)
                .to(t.dtype)
            )

        q, k, v = (
            t.unflatten(-1, (-1, self.head_dim))
            for t in project_attention_qkv(x, (self.q_proj, self.k_proj, self.v_proj))
        )
        return normalize(q, self.q_norm), normalize(k, self.k_norm), v


class MLP(nn.Module):
    save_preactivation: DType | None = None

    def __init__(self, c: ErgoConfig, *, shared: bool = False) -> None:
        super().__init__()
        mid = c.shared_intermediate_size if shared else c.first_dense_intermediate_size
        self.up_proj = Linear(c.hidden_size, mid, bias=False)
        self.down_proj = Linear(mid, c.hidden_size, bias=False)
        self.norm = _norm(c) if shared else None

    def forward(self, x: Tensor) -> Tensor:
        pre = self.up_proj(x).flatten(0, -2)
        factors = bf16_adapters(self.down_proj, pre.size(0)) if pre.is_cuda else None
        act, low = relu2(
            pre,
            self.save_preactivation,
            down_a=factors.a if factors else None,
            ends=factors.ends if factors else None,
        )
        if factors is None:
            y = self.down_proj(act)
        else:
            assert low is not None
            y = factors.project(act, low)
        if self.norm is not None:
            y = self.norm(y.float()).to(x.dtype)
        return y.view_as(x)


class MoE(nn.Module):
    def __init__(self, c: ErgoConfig, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        self.shared_experts = MLP(c, shared=True)
        self.gate = SigmoidRouter(
            c.hidden_size,
            c.num_experts,
            c.num_experts_per_tok,
            c.moe_routed_scaling_factor,
        )
        self.experts = ExpertBank(
            c.hidden_size,
            c.moe_intermediate_size,
            c.num_experts,
            expert_range,
            weight_format=DType.MXFP4,
            activation_format=DType.MXFP8,
            activation=MoEActivation.RELU2,
            output_norm_eps=c.rms_norm_eps,
        )

    def forward(self, x: Tensor, routing: LayerRouting) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        routed = self.experts(rows, ids, scores.to(rows.dtype).float())
        return (routed + self.shared_experts(rows)).view_as(x)


class ResidualGate(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, branch: Tensor, residual: Tensor) -> Tensor:
        gate = self.scale.sigmoid()
        skip = (1 + gate).sqrt() * torch.exp(-0.5 * F.softplus(self.scale))
        return gate * branch + skip * residual


class Layer(nn.Module):
    def __init__(
        self, c: ErgoConfig, i: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.self_attn = ErgoAttention(c, i)
        self.mlp = MLP(c) if i < c.num_dense_blocks else MoE(c, expert_range)
        self.attention_norm = _norm(c)
        self.post_attention_norm = _norm(c)
        self.ffn_norm = _norm(c)
        self.post_ffn_norm = _norm(c)
        self.post_attention_residual = ResidualGate(c.hidden_size)
        self.post_ffn_residual = ResidualGate(c.hidden_size)

    def forward(
        self, x: Tensor, tables: Rotary, layout: TokenLayout, routing: LayerRouting
    ) -> Tensor:
        dtype = self.self_attn.o_proj.weight.dtype
        update = self.self_attn(self.attention_norm(x).to(dtype), tables, layout)
        x = self.post_attention_residual(self.post_attention_norm(update.float()), x)
        hidden = self.ffn_norm(x).to(dtype)
        update = (
            self.mlp(hidden, routing) if isinstance(self.mlp, MoE) else self.mlp(hidden)
        )
        return self.post_ffn_residual(self.post_ffn_norm(update.float()), x)


class Decoder(nn.Module):
    def __init__(self, c: ErgoConfig, expert_range: tuple[int, int] | None) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(
            c.vocab_size, c.hidden_size, dtype=torch.float32
        )
        self.layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        self.norm = _norm(c)


class Ergo(RoutedModel):
    lora_attention_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_mlp_targets = ("up_proj", "down_proj")
    lm_head: Linear | LoRALinear

    def __init__(
        self,
        c: ErgoConfig,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.config = c
        self.vocab_size = c.vocab_size
        self.max_seq_len = c.max_position_embeddings
        self._top_k = c.num_experts_per_tok
        self.model = Decoder(c, expert_range)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False, fp32_output=True)

    @property
    def backbone(self) -> Decoder:
        return self.model

    def input_embedding(self) -> nn.Embedding:
        return self.model.embed_tokens

    def decoder_layers(self) -> Sequence[Layer]:
        return cast(Sequence[Layer], self.model.layers)

    def configure_training(self, config: TrainingConfig) -> None:
        configure_fp4_training(self, config)
        for m in self.modules():
            if isinstance(m, MLP):
                m.save_preactivation = self._save_preactivation

    def _forward_hidden(
        self, input_ids: Tensor, layout: TokenLayout, images: ImageBatch | None
    ) -> Tensor:
        if images is not None:
            raise ValueError("Ergo is text-only")
        c = self.config
        x = self.model.embed_tokens(input_ids)
        exponents = (
            torch.arange(0, c.head_dim, 2, dtype=torch.float32, device=x.device)
            / c.head_dim
        )
        freq = 1.0 / (c.rope_theta**exponents)
        angles = layout.position_ids.double()[..., None, None] * freq.double()
        tables = angles.cos().float(), angles.sin().float()
        for layer in self.decoder_layers():
            x = run_layer(self.checkpointing, layer, x, tables, layout, LayerRouting())
        return self.model.norm(x).to(self.lm_head.weight.dtype)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c, lora = self.config, batch.lora
        h = c.hidden_size
        rank = lora.rank if lora and lora.train_mlp else 0
        grad = batch.train_base
        total = FlopCount()
        for layer in self.decoder_layers():
            attn = attention_flops(
                batch,
                width=h,
                heads=c.num_attention_heads,
                kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                input_grad=grad,
                window=layer.self_attn.sliding_window,
            )
            total += attn
            grad = bool(attn.backward)
            mid = c.first_dense_intermediate_size
            if isinstance(layer.mlp, MoE):
                mid = c.shared_intermediate_size
                total += gated_moe_flops(
                    batch,
                    width=h,
                    intermediate=c.moe_intermediate_size,
                    experts=c.num_experts,
                    top_k=c.num_experts_per_tok,
                    input_grad=grad,
                    gated=False,
                )
            total += linear_flops(batch, h, mid, input_grad=grad, rank=rank)
            grad = grad or bool(rank)
            total += linear_flops(batch, mid, h, input_grad=grad, rank=rank)
        return total + head_flops(batch, h, c.vocab_size, grad)
