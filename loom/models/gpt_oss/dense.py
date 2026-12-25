"""GPT-OSS normalizes and applies the gain in FP32 before rounding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.layers.gqa import Attention, Rotary, rotate
from loom.layers.linear import normalized_input, project_attention_qkv

if TYPE_CHECKING:
    from transformers import GptOssConfig


class RMSNorm(nn.Module):
    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size, dtype=dtype))
        self.eps = config.rms_norm_eps

    def _normalize(self, x: Tensor) -> Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            from quack.rmsnorm import rmsnorm

            return rmsnorm(x, self.weight, eps=self.eps)
        y = x.float()
        return (
            y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps) * self.weight
        ).to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        return normalized_input(x, self._normalize)


class GptOssAttention(Attention):
    def __init__(self, config: GptOssConfig, index: int, dtype: torch.dtype) -> None:
        super().__init__(config, index, dtype)
        self.sinks = nn.Parameter(torch.empty(config.num_attention_heads, dtype=dtype))
        nn.init.normal_(self.sinks, std=config.initializer_range)

    def project(self, x: Tensor, tables: Rotary) -> tuple[Tensor, Tensor, Tensor]:
        shape = (*x.shape[:-1], -1, self.head_dim)
        projected = project_attention_qkv(x, (self.q_proj, self.k_proj, self.v_proj))
        q, k, v = (t.view(shape) for t in projected)
        cos, sin = tables
        if (
            q.is_cuda
            and self.head_dim == 64
            and q.size(-2) + k.size(-2) <= 256
            and q.dtype == torch.bfloat16
            and cos.shape == (*q.shape[:2], 32)
        ):
            from loom.kernels.attention.rotary import rotary

            q, k = rotary(q, k, cos, sin)
        else:
            q, k = rotate(q, tables), rotate(k, tables)
        return q, k, v
