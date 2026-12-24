"""Gated grouped-query attention with fixed Q/K normalization and optional RoPE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.kernels.attention.gated import sigmoid_gate
from loom.layers.gqa import Attention as GroupedQueryAttention
from loom.layers.gqa import Rotary, rotate
from loom.layers.linear import Linear, project_lora_qkv

if TYPE_CHECKING:
    from transformers import MuseGlimmerTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


def fixed_rms_norm(
    x: Tensor, eps: float, scale: float = 1.0, tables: Rotary | None = None
) -> Tensor:
    """Normalize embeddings or attention heads, rounding before the query scale."""
    if x.is_cuda and x.dtype == torch.bfloat16:
        from loom.kernels.attention.rms_rope import rms_norm

        return rms_norm(x, scale, eps, rotary=tables)
    y = x.float()
    y = (y * torch.pow(y.square().mean(-1, keepdim=True) + eps, -0.5)).to(x.dtype)
    if scale != 1.0:
        y = y * scale
    return rotate(y, tables) if tables is not None else y


class Attention(GroupedQueryAttention):
    def __init__(
        self, config: MuseGlimmerTextConfig, index: int, dtype: torch.dtype
    ) -> None:
        super().__init__(config, index, dtype)
        self.gate_proj = Linear(
            config.hidden_size, self.q_proj.out_features, bias=False, dtype=dtype
        )
        self.eps = config.rms_norm_eps
        self.qk_scale_factor = config.qk_scale_factor
        assert config.layer_rope_theta is not None
        self.use_rope = bool(config.layer_rope_theta[index])

    def forward(
        self,
        x: Tensor,
        tables: Rotary,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        projections = self.q_proj, self.k_proj, self.v_proj, self.gate_proj
        shape = (*x.shape[:-1], -1, self.head_dim)
        q, k, v, gate = (t.view(shape) for t in project_lora_qkv(x, projections))
        rotary = tables if self.use_rope else None
        q = fixed_rms_norm(q, self.eps, self.qk_scale_factor, rotary)
        k = fixed_rms_norm(k, self.eps, tables=rotary)
        output = self.attend(q, k, v, packed, cp)
        return self.o_proj(sigmoid_gate(output, gate))
