"""Inkling 2 attention projections and document-local short convolutions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.attention.cp_exchange import left_halo
from loom.kernels.attention.gated import gated_attention
from loom.kernels.attention.relative.relative import relative_attention
from loom.kernels.attention.short_conv import short_conv
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.context import SegmentedShard

if TYPE_CHECKING:
    from loom.parallelism import ContextShard

    from .checkpoint import Inkling2Config


def _convolve(
    x: Tensor,
    positions: Tensor,
    taps: Tensor,
    dynamic: Tensor | None,
    halo: Tensor | None,
) -> Tensor:
    # [B,T,H,D], with one dynamic coefficient per head and delay.
    size = taps.size(0)
    heads = 1 if dynamic is None else dynamic.size(-2)
    source = x.float().unflatten(-1, (heads, -1))
    if halo is None:
        padded = F.pad(source, (0, 0, 0, 0, size - 1, 0))
    else:
        padded = torch.cat((halo.float().unflatten(-1, (heads, -1)), source), dim=1)
    result = torch.zeros_like(source)
    for tap in range(size):
        delay = size - 1 - tap if dynamic is None else tap
        left = size - 1 - delay
        values = padded[:, left : left + x.size(1)]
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
    if isinstance(cp, SegmentedShard):
        # Each document needs the end of its own preceding rank's slice.
        widths = [part.position_ids.size(1) for part in cp.parts]
        coefficients = (
            dynamic.split(widths, 1) if dynamic is not None else (None,) * len(widths)
        )
        return torch.cat(
            [
                _convolve_shard(rows, part.position_ids, weight, coeff, part)
                for rows, coeff, part in zip(
                    x.split(widths, 1), coefficients, cp.parts, strict=True
                )
            ],
            dim=1,
        )
    heads = dynamic.size(2) if dynamic is not None else x.size(-1) // 128
    if x.is_cuda and not weight.requires_grad and x.size(-1) == 128 * heads:
        return short_conv(x, positions, weight, dynamic, cp)
    # Native depthwise Conv1d stores the oldest tap first.
    taps = weight[:, 0].T.flip(0) if dynamic is None else weight
    return _convolve(x, positions, taps, dynamic, left_halo(x, taps.size(0) - 1, cp))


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


def _normalize_projections(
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
    key = _clip(key.unflatten(-1, kv_shape), limit)
    value = F.rms_norm(
        value.unflatten(-1, kv_shape).float(),
        (config.head_dim,),
        eps=config.rms_norm_eps,
    ).to(value.dtype)
    query = _clip(query.unflatten(-1, query_scale.shape), limit, query_scale)
    relative = _clip(
        relative.unflatten(-1, relative_scale.shape),
        config.rel_l2_clip_threshold,
        relative_scale,
    )
    if positions is not None:
        # Global layers round both projections to BF16 before applying tau.
        ratio = (positions + 1).float() / config.log_scaling_n_floor
        tau = (1 + config.log_scaling_alpha * ratio.clamp_min(1).log())[..., None, None]
        query = (query.float() * tau).to(query.dtype)
        relative = (relative.float() * tau).to(relative.dtype)
    return query, key, value, relative


_compiled_normalize = torch.compile(
    _normalize_projections,
    fullgraph=True,
    dynamic=True,
    options={"emulate_precision_casts": True},
)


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
        positions: Tensor,
        context_parallel: ContextShard | None = None,
        documents: tuple[int, ...] | None = None,
    ) -> Tensor:
        key = self.wk_dv(k_input)
        value = self.wv_dv(v_input)
        if self.window is None:
            key = self.k_sconv(key, positions, k_input, context_parallel)
            value = self.v_sconv(value, positions, v_input, context_parallel)
        else:
            key = self.k_sconv(key, positions, context_parallel)
            value = self.v_sconv(value, positions, context_parallel)
        # Avoid shape-specific compiled reductions when the pack changes.
        invariant = current_adapter_routing() is not None
        normalize = (
            _compiled_normalize
            if key.is_cuda and not invariant
            else _normalize_projections
        )
        query, key, value, relative = normalize(
            self.wq_du(q_input),
            key,
            value,
            self.wr_du(q_input),
            self.q_l2_clip.scale,
            self.rel_l2_clip.scale,
            positions if self.window is None else None,
            self.config,
        )

        def attend(
            q: Tensor, k: Tensor, v: Tensor, r: Tensor, cp: ContextShard | None
        ) -> tuple[Tensor, Tensor]:
            return relative_attention(
                q,
                k,
                v,
                r,
                self.rel_logits_proj.proj,
                cp.position_ids if cp is not None else positions,
                window=self.window,
                context_parallel=cp,
                max_local_tokens=self.max_local_tokens,
                documents=documents,
                batch_invariant=invariant,
            )

        if isinstance(context_parallel, SegmentedShard):
            # Each CP slice has a different prefix of keys. Keep the
            # projections, normalization and gates packed across documents.
            parts = context_parallel.parts
            widths = [part.position_ids.size(1) for part in parts]
            regions = zip(
                query.split(widths, 1),
                key.split(widths, 1),
                value.split(widths, 1),
                relative.split(widths, 1),
                parts,
                strict=True,
            )
            outputs, lses = zip(*(attend(*region) for region in regions), strict=True)
            output, lse = torch.cat(outputs, 1), torch.cat(lses, 1)
        else:
            output, lse = attend(query, key, value, relative, context_parallel)
        gated = gated_attention(
            output, lse, self.attn_sink_proj(q_input), self.gate_attn(q_input)
        )
        return self.wo_ud(gated)
