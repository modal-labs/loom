"""Grouped-query attention with rotary embeddings and optional sinks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.layers.linear import Linear

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loom.layers.context import TokenLayout
    from loom.numerics import DType


type Rotary = tuple[Tensor, Tensor]


class RotaryEmbedding(nn.Module):
    """Split-half tables shared by all layers in a microbatch."""

    def __init__(
        self, config: PretrainedConfig, device: torch.device, *, full_width: bool
    ) -> None:
        super().__init__()
        params = config.rope_parameters
        # Match checkpoint initialization on CPU and random initialization
        # on the requested device. CPU and CUDA pow differ near BF16 cutoffs.
        with torch.device("cpu" if device.type == "meta" else device):
            if params["rope_type"] == "default":
                dim = config.head_dim
                exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
                freq = 1.0 / (params["rope_theta"] ** exponents)
                self.gain = 1.0
            elif params["rope_type"] == "yarn":
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

                freq, self.gain = ROPE_INIT_FUNCTIONS["yarn"](config)
            else:
                raise ValueError(f"Unsupported rotary embedding {params['rope_type']}")
        # Fused RMSNorm + RoPE uses the table width as its rotary prefix.
        # Joint Q/K rotation consumes one value per pair.
        if full_width:
            freq = freq.repeat(2)
        self.inv_freq = nn.Buffer(freq, persistent=False)

    def forward(self, x: Tensor, positions: Tensor) -> Rotary:
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        return (angles.cos() * self.gain).to(x.dtype), (angles.sin() * self.gain).to(
            x.dtype
        )


def rotate(x: Tensor, tables: Rotary) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    cos, sin = (t[..., : a.size(-1)].unsqueeze(2) for t in tables)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    sinks: nn.Parameter | None

    def __init__(
        self,
        config: PretrainedConfig,
        index: int,
        dtype: torch.dtype,
        *,
        weight_format: DType | None = None,
    ) -> None:
        super().__init__()
        width = config.hidden_size
        self.head_dim = config.head_dim
        q = config.num_attention_heads * self.head_dim
        kv = config.num_key_value_heads * self.head_dim
        bias = config.attention_bias
        self.q_proj = Linear(
            width, q, bias=bias, dtype=dtype, weight_format=weight_format
        )
        self.k_proj = Linear(
            width, kv, bias=bias, dtype=dtype, weight_format=weight_format
        )
        self.v_proj = Linear(
            width, kv, bias=bias, dtype=dtype, weight_format=weight_format
        )
        self.o_proj = Linear(
            q, width, bias=bias, dtype=dtype, weight_format=weight_format
        )
        self.sinks = None
        self.layer_type = config.layer_types[index]
        self.sliding_window = (
            config.sliding_window if self.layer_type == "sliding_attention" else None
        )

    def project(self, x: Tensor, tables: Rotary) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

    def forward(self, x: Tensor, tables: Rotary, layout: TokenLayout) -> Tensor:
        q, k, v = self.project(x, tables)
        return self.o_proj(self.attend(q, k, v, layout).flatten(-2))

    def attend(self, q: Tensor, k: Tensor, v: Tensor, layout: TokenLayout) -> Tensor:
        if q.device.type == "cpu" and layout.cp is None:
            lengths = layout.documents.physical_lengths
            if q.size(0) == 1 and len(set(lengths)) == 1:
                # Restore independent rows for the rectangular CPU reference.
                shape = (len(lengths), lengths[0])
                rows = (t.reshape(*shape, *t.shape[2:]) for t in (q, k, v))
                return self._eager(*rows).reshape_as(q)

        from loom.kernels.attention.cp.causal import context_parallel_attention

        return context_parallel_attention(
            q,
            k,
            v,
            group=layout.cp.group if layout.cp else None,
            packed=layout.documents,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
        )

    def _eager(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Unpacked CPU reference, including GPT-OSS's BF16 sink softmax."""
        groups = q.size(2) // k.size(2)
        q = q.transpose(1, 2)
        k, v = (t.transpose(1, 2).repeat_interleave(groups, dim=1) for t in (k, v))
        scores = (q @ k.mT) * self.head_dim**-0.5
        pos = torch.arange(q.size(2), device=q.device)
        distance = pos[:, None] - pos
        scores.masked_fill_(distance < 0, -torch.inf)
        if self.sliding_window is not None:
            scores.masked_fill_(distance >= self.sliding_window, -torch.inf)
        if self.sinks is not None:
            sinks = self.sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
            logits = torch.cat((scores, sinks), -1)
            logits = logits - logits.max(-1, keepdim=True).values
            weights = logits.softmax(-1)[..., :-1]
        else:
            weights = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
        return (weights @ v).transpose(1, 2).contiguous()
