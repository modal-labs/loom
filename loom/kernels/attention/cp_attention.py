"""Context-parallel causal attention with per-document zigzag and KV all-gather."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from ...parallelism import ContextLayout
from .cp_gather import GatherKV, query_regions
from .fa4 import fa4_attention

if TYPE_CHECKING:
    from ...engine import PackedDocuments


type Attention = Callable[[Tensor, Tensor, Tensor], Tensor]
type LatentAttention = Callable[[Tensor, Tensor, Tensor, Attention], Tensor]


def context_parallel_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    group: dist.ProcessGroup | None,
    packed: PackedDocuments | None = None,
    scaling: float | None = None,
    sliding_window: int | None = None,
    sinks: Tensor | None = None,
    latent_attention: LatentAttention | None = None,
) -> Tensor:
    """Attend over mirrored chunks of each document.

    Q, K, V and the result use [batch, local_sequence, heads, head_dim]. Each
    document has 2 * world equal chunks. Rank r owns chunks r and 2 * world
    - 1 - r in document order. Packed offsets cover the complete sequence.
    A window includes the current token. KV all-gather keeps all query heads
    on the token owner.
    For MLA, pass the latent and shared key channels as K and V. latent_attention
    projects each visible prefix locally after the collective.
    Sum replicated parameter gradients over CP when applying the optimizer update.
    """
    world = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[:2] != k.shape[:2]
        or k.shape[:3] != v.shape[:3]
        or (latent_attention is None and q.size(-1) != k.size(-1))
        or min(*q.shape, k.size(2), v.size(-1)) < 1
        or q.size(2) % k.size(2)
        or q.device != k.device
        or q.device != v.device
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or not q.is_floating_point()
    ):
        raise ValueError(
            "expected compatible floating-point Q/K/V [B,S,H,D] and query heads divisible by KV heads"
        )
    batch, local, heads, dim = q.shape
    lengths = (local,) * world
    if packed is not None and (
        batch != 1
        or sum(packed.physical_lengths) != sum(lengths)
        or packed.cu_seqlens.device != q.device
    ):
        raise ValueError(
            "packed offsets must describe the full sequence of a single packed row"
        )
    if sinks is not None and (
        sinks.shape != (heads,)
        or sinks.device != q.device
        or not sinks.is_floating_point()
    ):
        raise ValueError("expected one floating-point attention sink per query head")
    if sliding_window is not None and sliding_window < 1:
        raise ValueError("sliding_window must include at least the current token")
    scale = dim**-0.5 if scaling is None else scaling

    def run(
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        pairs: tuple[tuple[int, int], ...] | None = None,
    ) -> Tensor:
        attend = partial(
            fa4_attention,
            scaling=scale,
            sliding_window=sliding_window,
            sinks=sinks,
            packed=packed if pairs is None else None,
            query_key_lengths=pairs,
        )
        if latent_attention is None:
            return attend(query, keys, values)
        return latent_attention(query, keys, values, attend)

    if group is None or world == 1:
        return run(q, k, v)

    # Treat each row as a document so both mirrored prefixes use one
    # packed gather and one varlen FA4 call, even for a single sequence.
    docs = packed.physical_lengths if packed else (local * world,) * batch
    lengths = (batch * local,) * world
    q, k, v = (x.flatten(0, 1).unsqueeze(0) for x in (q, k, v))
    regions = query_regions(
        lengths,
        rank,
        ContextLayout.ZIGZAG,
        docs,
        sliding_window,
        # Trim only whole FA4 key tiles so a change in CP cuts preserves
        # the document-relative softmax reduction order.
        kv_alignment=128,
    )
    # A peer can need remote KV gradients even if the inputs on this
    # rank are frozen. All ranks must enter the reduce-scatter backward.
    if torch.is_grad_enabled() and not (k.requires_grad or v.requires_grad):
        k = k.detach().requires_grad_()
    with torch.profiler.record_function("loom.cp.all_gather_kv"):
        keys, values = GatherKV.apply(
            k,
            v,
            lengths,
            ContextLayout.ZIGZAG,
            tuple(span for span, _ in regions),
            group,
            True,
            docs,
        )
    with torch.profiler.record_function("loom.cp.attention"):
        pairs = tuple(pair for _, pairs in regions for pair in pairs)
        return run(q, keys, values, pairs).reshape(batch, local, heads, -1)
