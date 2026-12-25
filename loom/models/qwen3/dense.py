"""Qwen3 rounds normalized activations before applying the gain and RoPE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.layers.gqa import Attention, Rotary, rotate
from loom.layers.linear import project_lora_qkv

if TYPE_CHECKING:
    from transformers import Qwen3Config

    from loom.numerics import DType


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype))
        self.eps = eps

    def forward(self, x: Tensor, tables: Rotary | None = None) -> Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            from loom.kernels.attention.rms_rope import rms_norm

            return rms_norm(x, self.weight, self.eps, rotary=tables)
        y = x.float()
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight
        return rotate(y, tables) if tables is not None else y


class Qwen3Attention(Attention):
    def __init__(
        self,
        config: Qwen3Config,
        index: int,
        dtype: torch.dtype,
        weight_format: DType | None,
    ) -> None:
        super().__init__(config, index, dtype, weight_format=weight_format)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype)

    def project(self, x: Tensor, tables: Rotary) -> tuple[Tensor, Tensor, Tensor]:
        shape = (*x.shape[:-1], -1, self.head_dim)
        q, k, v = project_lora_qkv(x, (self.q_proj, self.k_proj, self.v_proj))
        return (
            self.q_norm(q.view(shape), tables),
            self.k_norm(k.view(shape), tables),
            v.view(shape),
        )
