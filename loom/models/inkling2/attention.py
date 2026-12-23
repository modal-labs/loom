"""Inkling 2 attention projections and document-local short convolutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.attention.gated import gated_attention
from loom.kernels.attention.relative.attention import relative_attention
from loom.kernels.attention.relative.normalize import NormalizeProjections
from loom.kernels.attention.short_conv import short_conv
from loom.layers.context import CausalHistory

if TYPE_CHECKING:
    from loom.parallelism import ContextShard

    from .checkpoint import Inkling2Config


@dataclass(frozen=True)
class Sequence:
    """Scale global queries by position, but bound every lookback by the document."""

    positions: Tensor
    history: Tensor
    context_parallel: ContextShard | None = None
    documents: tuple[int, ...] | None = None


def _convolve(
    x: Tensor,
    positions: Tensor,
    taps: Tensor,
    dynamic: Tensor | None,
    cp: ContextShard | None,
) -> Tensor:
    # [B,T,H,D], with one dynamic coefficient per head and delay.
    size = taps.size(0)
    heads = 1 if dynamic is None else dynamic.size(-2)
    source = x.float().unflatten(-1, (heads, -1))
    history = CausalHistory(source, size - 1, cp)
    result = torch.zeros_like(source)
    for tap in range(size):
        delay = size - 1 - tap if dynamic is None else tap
        values = history.lag(delay)
        scale = taps[delay].float().view(heads, -1)
        if dynamic is not None:
            scale = scale + dynamic[..., delay, None].float()
        valid = (positions >= delay)[..., None, None]
        result = torch.addcmul(result, torch.where(valid, values, 0.0), scale)
    variance = size + 1 if dynamic is None else 2 * size + 1
    return ((result + source).flatten(-2) * variance**-0.5).to(x.dtype)


def _convolve_shard(
    x: Tensor,
    positions: Tensor,
    weight: Tensor,
    dynamic: Tensor | None,
    cp: ContextShard | None,
) -> Tensor:
    heads = dynamic.size(2) if dynamic is not None else x.size(-1) // 128
    if x.is_cuda and not weight.requires_grad and x.size(-1) == 128 * heads:
        return short_conv(x, positions, weight, dynamic, cp)
    # Native depthwise Conv1d stores the oldest tap first.
    taps = weight[:, 0].T.flip(0) if dynamic is None else weight
    return _convolve(x, positions, taps, dynamic, cp)


class ShortConv(nn.Module):
    def __init__(self, width: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, 1, kernel_size))
        nn.init.normal_(self.weight)

    def forward(
        self, x: Tensor, positions: Tensor, context_parallel: ContextShard | None = None
    ) -> Tensor:
        return _convolve_shard(x, positions, self.weight, None, context_parallel)


class _DynamicConv(nn.Module):
    def __init__(self, width: int, heads: int, dim: int, size: int) -> None:
        super().__init__()
        self.static_w = nn.Parameter(torch.empty(size, heads * dim))
        self.weight_proj = nn.Parameter(torch.empty(heads * size, width))
        nn.init.normal_(self.static_w)
        nn.init.normal_(self.weight_proj, std=width**-0.5)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        source: Tensor,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        # Native dynamic convolutions store delay zero first in both tensors.
        weights = F.linear(source, self.weight_proj)
        dynamic = weights.unflatten(-1, (-1, self.static_w.size(0)))
        return _convolve_shard(x, positions, self.static_w, dynamic, context_parallel)


def _clip(x: Tensor, limit: float, gain: Tensor | None = None) -> Tensor:
    values = x.float() if gain is None else x.float() * gain.float()
    length = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    return (values * (limit / (length + 1e-6)).clamp_max(1)).to(x.dtype)


class _ClipScale(nn.Module):
    def __init__(self, heads: int, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(heads, dim))


def normalize_projections(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    relative: Tensor,
    query_scale: Tensor,
    relative_scale: Tensor,
    positions: Tensor | None,
    config: Inkling2Config,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    kv_shape = (config.num_key_value_heads, config.head_dim)
    limit = config.qk_l2_clip_threshold
    query = query.unflatten(-1, query_scale.shape)
    key, value = key.unflatten(-1, kv_shape), value.unflatten(-1, kv_shape)
    relative = relative.unflatten(-1, relative_scale.shape)
    if (
        query.is_cuda
        and not query_scale.requires_grad
        and not relative_scale.requires_grad
        and config.head_dim == 128
        and config.d_rel == 16
    ):
        if positions is not None:
            positions = positions.expand(query.shape[:2]).contiguous()
        return NormalizeProjections.apply(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            relative.contiguous(),
            query_scale.contiguous(),
            relative_scale.contiguous(),
            positions,
            (
                limit,
                config.rel_l2_clip_threshold,
                config.rms_norm_eps,
                config.log_scaling_n_floor,
                config.log_scaling_alpha,
            ),
        )
    key = _clip(key, limit)
    value = F.rms_norm(value.float(), (config.head_dim,), eps=config.rms_norm_eps).to(
        value.dtype
    )
    query = _clip(query, limit, query_scale)
    relative = _clip(relative, config.rel_l2_clip_threshold, relative_scale)
    if positions is not None:
        # Global layers round both projections to BF16 before applying tau.
        ratio = (positions + 1).float() / config.log_scaling_n_floor
        tau = (1 + config.log_scaling_alpha * ratio.clamp_min(1).log())[..., None, None]
        query = (query.float() * tau).to(query.dtype)
        relative = (relative.float() * tau).to(relative.dtype)
    return query, key, value, relative


class _RelativeLogits(nn.Module):
    def __init__(self, dim: int, extent: int) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.empty(dim, extent))
        nn.init.normal_(self.proj, std=dim**-0.5)


class Attention(nn.Module):
    def __init__(self, config: Inkling2Config, *, local: bool) -> None:
        super().__init__()
        width = config.hidden_size
        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        dim = config.head_dim
        self.window = config.sliding_window_size if local else None
        self.max_local_tokens: int | None = None
        self.config = config
        self.wq_du = nn.Linear(width, heads * dim, bias=False)
        self.wk_dv = nn.Linear(width, kv_heads * dim, bias=False)
        self.wv_dv = nn.Linear(width, kv_heads * dim, bias=False)
        self.wr_du = nn.Linear(width, heads * config.d_rel, bias=False)
        self.gate_attn = nn.Linear(width, heads * dim, bias=False)
        self.attn_sink_proj = nn.Linear(width, heads, bias=False)
        self.wo_ud = nn.Linear(heads * dim, width, bias=False)
        self.q_l2_clip = _ClipScale(heads, dim)
        self.rel_l2_clip = _ClipScale(heads, config.d_rel)
        self.rel_logits_proj = _RelativeLogits(
            config.d_rel, self.window or config.rel_extent
        )
        size = config.sconv_kernel_size
        if local:
            self.k_sconv = ShortConv(kv_heads * dim, size)
            self.v_sconv = ShortConv(kv_heads * dim, size)
        else:
            self.k_sconv = _DynamicConv(width, kv_heads, dim, size)
            self.v_sconv = _DynamicConv(width, kv_heads, dim, size)

    def forward(
        self,
        q_input: Tensor,
        k_input: Tensor,
        v_input: Tensor,
        sequence: Sequence,
    ) -> Tensor:
        positions, context_parallel = sequence.history, sequence.context_parallel
        key = self.wk_dv(k_input)
        value = self.wv_dv(v_input)
        if self.window is None:
            key = self.k_sconv(key, positions, k_input, context_parallel)
            value = self.v_sconv(value, positions, v_input, context_parallel)
        else:
            key = self.k_sconv(key, positions, context_parallel)
            value = self.v_sconv(value, positions, context_parallel)
        query, key, value, relative = normalize_projections(
            self.wq_du(q_input),
            key,
            value,
            self.wr_du(q_input),
            self.q_l2_clip.scale,
            self.rel_l2_clip.scale,
            sequence.positions if self.window is None else None,
            self.config,
        )

        output, lse = relative_attention(
            query,
            key,
            value,
            relative,
            self.rel_logits_proj.proj,
            positions,
            window=self.window,
            context_parallel=context_parallel,
            max_local_tokens=self.max_local_tokens,
            documents=sequence.documents,
        )
        gated = gated_attention(
            output, lse, self.attn_sink_proj(q_input), self.gate_attn(q_input)
        )
        return self.wo_ud(gated)
