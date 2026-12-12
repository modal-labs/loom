"""Context-parallel causal attention with KV all-gather or the Ulysses sequence/head exchange."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from itertools import accumulate
from math import gcd
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from .cp_exchange import HeadsToSequence, SequenceToHeads
from .cp_gather import GatherKV, Layout, query_regions
from .fa4 import fa4_attention
from .torch_attention import torch_attention

if TYPE_CHECKING:
    from ..engine import PackedDocuments


def _local_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    packed: PackedDocuments | None,
    scaling: float,
    sliding_window: int | None,
    sinks: Tensor | None,
    backend: Literal["auto", "fa4", "torch"],
    query_key_lengths: tuple[tuple[int, int], ...] | None = None,
) -> Tensor:
    if backend != "torch":
        major = torch.cuda.get_device_capability(q.device)[0] if q.is_cuda else 0
        d, dv = q.size(-1), v.size(-1)
        supported = (
            major in (9, 10, 11)
            and q.dtype in (torch.float16, torch.bfloat16)
            and (
                sinks is None
                or sinks.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )
            and d % 8 == dv % 8 == 0
            and (
                max(d, dv) <= (256 if major == 9 else 128)
                or (d, dv) in ((192, 128), (256, 256))
            )
        )
        if not supported and backend == "fa4":
            raise ValueError(
                "FA4 requires supported CUDA head dimensions and FP16 or BF16 inputs on Hopper or Blackwell"
            )
        if supported:
            try:
                return fa4_attention(
                    q,
                    k,
                    v,
                    scaling,
                    sliding_window,
                    sinks,
                    packed,
                    query_key_lengths=query_key_lengths,
                )
            except ImportError:
                if backend == "fa4":
                    raise

    if query_key_lengths is None and packed is not None:
        query_key_lengths = tuple((n, n) for n in packed.physical_lengths)
    if not query_key_lengths or len(query_key_lengths) == 1:
        return torch_attention(q, k, v, scaling, sliding_window, sinks)
    q_lengths, k_lengths = zip(*query_key_lengths, strict=True)
    documents = (
        q.split(q_lengths, dim=1),
        k.split(k_lengths, dim=1),
        v.split(k_lengths, dim=1),
    )
    return torch.cat(
        [
            torch_attention(a, b, c, scaling, sliding_window, sinks)
            for a, b, c in zip(*documents, strict=True)
        ],
        dim=1,
    )


def context_parallel_attention(
    q: Tensor | Callable[[], Tensor],
    k: Tensor,
    v: Tensor,
    *,
    group: dist.ProcessGroup | None,
    packed: PackedDocuments | None = None,
    sequence_lengths: tuple[int, ...] | None = None,
    scaling: float | None = None,
    sliding_window: int | None = None,
    sinks: Tensor | None = None,
    backend: Literal["auto", "fa4", "torch"] = "auto",
    strategy: Literal["all-gather", "ulysses"] = "all-gather",
    sequence_layout: Layout = "contiguous",
    gather_stream: torch.cuda.Stream | None = None,
    split_query: bool = True,
    fused_kv: bool = True,
) -> Tensor:
    """Attend over contiguous shards in rank order or mirrored pairs of equal chunks.

    Q, K, V and the result use [batch, local_sequence, heads, head_dim]. Rank
    lengths default to equal and can differ when supplied on all ranks. Packed
    offsets cover the complete sequence. A window includes the current token.
    KV all-gather keeps all query heads on the token owner. Its zigzag layout
    expects local chunks [rank, 2 * world - 1 - rank] from 2 * world equal
    chunks per document, in document order. Ulysses exchanges contiguous input shards for head shards.
    Sum replicated parameter gradients over CP when applying the optimizer update.

    To overlap Q projection with the KV exchange, produce K/V on the caller's
    stream, then pass a Q factory and a dedicated CUDA gather_stream. Attention
    joins the branches before consuming their results. PyTorch autograd runs
    the gather's adjoint on the same dedicated stream.
    """
    world = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    if gather_stream is not None:
        if (
            strategy != "all-gather"
            or world < 2
            or not callable(q)
            or not k.is_cuda
            or gather_stream.device != k.device
        ):
            raise ValueError(
                "gather_stream requires distributed KV all-gather, a Q factory and a stream on K's CUDA device"
            )
        caller = torch.cuda.current_stream(k.device)
        # Only the work producing K/V precedes the event. Q can now execute
        # concurrently with KV packing, all-gather and the final zigzag reorder.
        gather_stream.wait_stream(caller)
    if callable(q):
        with torch.profiler.record_function("loom.cp.query_projection"):
            q = q()
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[:2] != k.shape[:2]
        or k.shape[:3] != v.shape[:3]
        or q.size(-1) != k.size(-1)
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
    lengths = (local,) * world if sequence_lengths is None else tuple(sequence_lengths)
    if len(lengths) != world or min(lengths) < 1 or lengths[rank] != local:
        raise ValueError(
            "sequence_lengths must describe each CP rank's contiguous shard"
        )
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
    if backend not in ("auto", "fa4", "torch"):
        raise ValueError("attention backend must be auto, fa4 or torch")
    if strategy not in ("all-gather", "ulysses"):
        raise ValueError("strategy must be all-gather or ulysses")
    if sequence_layout not in ("contiguous", "zigzag"):
        raise ValueError("sequence_layout must be contiguous or zigzag")
    if world > 1 and sequence_layout == "zigzag" and strategy != "all-gather":
        raise ValueError("zigzag layout requires the all-gather strategy")
    scale = dim**-0.5 if scaling is None else scaling
    if group is None or world == 1:
        return _local_attention(q, k, v, packed, scale, sliding_window, sinks, backend)

    if strategy == "all-gather":
        regions = query_regions(
            lengths,
            rank,
            sequence_layout,
            packed.physical_lengths if packed is not None else None,
            sliding_window,
        )
        batched_prefixes = (
            sequence_layout == "zigzag"
            and packed is not None
            and len(packed.physical_lengths) > 1
        )
        # A peer can need remote KV gradients even if the inputs on this
        # rank are frozen. All ranks must enter the reduce-scatter backward.
        if torch.is_grad_enabled() and not (k.requires_grad or v.requires_grad):
            k = k.detach().requires_grad_()
        with (
            torch.profiler.record_function("loom.cp.all_gather_kv"),
            torch.cuda.stream(gather_stream)
            if gather_stream is not None
            else nullcontext(),
        ):
            if gather_stream is not None:
                k.record_stream(gather_stream)
                v.record_stream(gather_stream)
            views = GatherKV.apply(
                k,
                v,
                lengths,
                sequence_layout,
                tuple(span for span, _ in regions),
                group,
                fused_kv,
                packed.physical_lengths if batched_prefixes else None,
            )
        if gather_stream is not None:
            caller.wait_stream(gather_stream)
            for view in views:
                view.record_stream(caller)
        outputs = []
        with torch.profiler.record_function("loom.cp.attention"):
            if batched_prefixes:
                # Local queries follow document order. The gather packed the
                # corresponding visible KV prefixes for one varlen FA4 call.
                return _local_attention(
                    q,
                    views[0],
                    views[1],
                    None,
                    scale,
                    sliding_window,
                    sinks,
                    backend,
                    tuple(pair for _, pairs in regions for pair in pairs),
                )
            counts = [sum(length for length, _ in pairs) for _, pairs in regions]
            if split_query:
                # A single split lets autograd concatenate the disjoint dQ
                # chunks once, avoiding per-slice zero fills and accumulation.
                queries = q.split(counts, dim=1) if len(counts) > 1 else (q,)
            else:
                queries = (
                    q[:, end - count : end]
                    for end, count in zip(accumulate(counts), counts, strict=True)
                )
            for query, (_, pairs), keys, values in zip(
                queries, regions, views[::2], views[1::2], strict=True
            ):
                outputs.append(
                    _local_attention(
                        query,
                        keys,
                        values,
                        None,
                        scale,
                        sliding_window,
                        sinks,
                        backend,
                        pairs,
                    )
                )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)

    # Split each KV group only where a CP rank boundary requires it. This
    # sends one KV head per rank for MQA and preserves normal GQA when the
    # number of KV heads divides evenly across ranks.
    local_heads = (heads + world - 1) // world
    padded = local_heads * world - heads
    queries_per_kv = heads // k.size(2)
    group_size = gcd(local_heads, queries_per_kv)
    copies = queries_per_kv // group_size
    if copies > 1:
        k, v = (t.repeat_interleave(copies, dim=2) for t in (k, v))
    if padded:
        q = F.pad(q, (0, 0, 0, padded))
        k, v = (F.pad(t, (0, 0, 0, padded // group_size)) for t in (k, v))
    if sinks is not None:
        sinks = (F.pad(sinks, (0, padded)) if padded else sinks).narrow(
            0, rank * local_heads, local_heads
        )

    # Keep collective backward participation identical when a local shard uses
    # only frozen adapters while other ranks need trainable input gradients.
    if torch.is_grad_enabled() and not any(t.requires_grad for t in (q, k, v)):
        q = q.detach().requires_grad_()
    with torch.profiler.record_function("loom.cp.exchange_qkv"):
        qh, kh, vh = SequenceToHeads.apply(q, k, v, lengths, group)
    with torch.profiler.record_function("loom.cp.attention"):
        out = _local_attention(
            qh, kh, vh, packed, scale, sliding_window, sinks, backend
        )
    with torch.profiler.record_function("loom.cp.exchange_output"):
        out = HeadsToSequence.apply(out, local, lengths, group)
    return out[:, :, :heads] if padded else out
