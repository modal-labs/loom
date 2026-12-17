"""Context-parallel causal attention with per-document zigzag and KV all-gather."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from ...parallelism import ContextLayout
from .cp_gather import GatherKV, query_regions
from .fa4 import fa4_attention

if TYPE_CHECKING:
    from ...engine import PackedDocuments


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
    expand_kv: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]] | None = None,
    batch_invariant: bool = False,
) -> Tensor:
    """Attend over mirrored chunks of each document.

    Q, K, V and the result use [batch, local_sequence, heads, head_dim]. Each
    document has 2 * world equal chunks. Rank r owns chunks r and 2 * world
    - 1 - r in document order. Packed offsets cover the complete sequence.
    A window includes the current token. KV all-gather keeps all query heads
    on the token owner.
    For MLA, pass the latent and shared key channels as K and V. expand_kv
    projects each visible prefix locally after the collective.
    With batch_invariant, use the same packed kernels and reduction order
    for a single document and for a pack containing other documents.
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
        or (expand_kv is None and q.size(-1) != k.size(-1))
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
    if group is None or world == 1:
        if expand_kv is not None:
            k, v = expand_kv(k, v)
        return fa4_attention(
            q,
            k,
            v,
            scale,
            sliding_window,
            sinks,
            packed,
            batch_invariant=batch_invariant,
        )

    regions = query_regions(
        lengths,
        rank,
        ContextLayout.ZIGZAG,
        packed.physical_lengths if packed is not None else None,
        sliding_window,
        # A growing prefix moves the CP cut. Trim only whole FA4 key tiles
        # so a sliding window retains its document-relative softmax order.
        kv_alignment=128 if batch_invariant else 1,
    )
    batched_prefixes = packed is not None and (
        batch_invariant or len(packed.physical_lengths) > 1
    )
    # A peer can need remote KV gradients even if the inputs on this
    # rank are frozen. All ranks must enter the reduce-scatter backward.
    if torch.is_grad_enabled() and not (k.requires_grad or v.requires_grad):
        k = k.detach().requires_grad_()
    with torch.profiler.record_function("loom.cp.all_gather_kv"):
        views = GatherKV.apply(
            k,
            v,
            lengths,
            ContextLayout.ZIGZAG,
            tuple(span for span, _ in regions),
            group,
            True,
            packed.physical_lengths if batched_prefixes else None,
        )
    outputs = []
    with torch.profiler.record_function("loom.cp.attention"):
        if batched_prefixes:
            # Local queries follow document order. The gather packed the
            # corresponding visible KV prefixes for one varlen FA4 call.
            keys, values = views
            if expand_kv is not None:
                keys, values = expand_kv(keys, values)
            return fa4_attention(
                q,
                keys,
                values,
                scale,
                sliding_window,
                sinks,
                packed=None,
                query_key_lengths=tuple(pair for _, pairs in regions for pair in pairs),
                batch_invariant=batch_invariant,
            )
        # A single document contributes two equal query chunks per rank.
        for query, (_, pairs), keys, values in zip(
            q.chunk(2, dim=1), regions, views[::2], views[1::2], strict=True
        ):
            if expand_kv is not None:
                keys, values = expand_kv(keys, values)
            outputs.append(
                fa4_attention(
                    query,
                    keys,
                    values,
                    scale,
                    sliding_window,
                    sinks,
                    packed=None,
                    query_key_lengths=pairs,
                )
            )
    return torch.cat(outputs, dim=1)
