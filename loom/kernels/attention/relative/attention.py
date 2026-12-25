"""Packed grouped-query attention with a learned query-relative bias."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from loom.parallelism import ContextShard

from ...autograd import Function, FunctionCtx
from ..cp.exchange import HaloExchange
from ..cp.gather import gather_kv, query_regions
from ..fa4 import _offsets


def _indices(
    widths: tuple[int, ...], starts: np.ndarray, device: torch.device
) -> Tensor:
    """Map packed row ranges to one gather without splitting the tensors."""
    src = np.arange(sum(widths)) + np.repeat(
        starts - np.cumsum((0, *widths[:-1])), widths
    )
    return torch.from_numpy(src).to(device, non_blocking=True)


class _RowsCtx(FunctionCtx[Tensor]):
    rows: int


class _SelectRows(Function):
    """Each selected row has one writer, so the adjoint needs no reduction."""

    @staticmethod
    def forward(ctx: _RowsCtx, x: Tensor, index: Tensor) -> Tensor:
        ctx.rows = len(x)
        ctx.save_for_backward(index)
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx: _RowsCtx, grad: Tensor) -> tuple[Tensor, None]:
        (index,) = ctx.saved_tensors
        out = grad.new_zeros(ctx.rows, *grad.shape[1:])
        return out.index_copy_(0, index, grad), None


def _window_pairs(
    pairs: tuple[tuple[int, int], ...], window: int
) -> tuple[tuple[int, int], ...]:
    # Trim only complete key tiles, keeping the tile origin fixed in each doc.
    return tuple((q, k - max(0, k - q + 1 - window) // 128 * 128) for q, k in pairs)


def _distant_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pairs: tuple[tuple[int, int], ...],
    extent: int,
) -> tuple[Tensor, Tensor]:
    """Causal FA4 on the part of each document beyond the learned bias."""
    from flash_attn.cute import flash_attn_varlen_func

    # Bottom-right alignment makes key j visible at query j + extent.
    # A CP shard can start mid-document, so its first queries may already
    # have distant keys. Omit empty rows and restore them after the kernel.
    q_sizes, k_sizes = zip(*pairs, strict=True)
    widths = tuple(max(0, min(qn, kn - extent)) for qn, kn in pairs)
    far_q = tuple(n for n in widths if n)
    far_k = tuple(n - extent for n in k_sizes if n > extent)
    qi = _indices(widths, np.cumsum(q_sizes) - widths, q.device)
    ki = _indices(
        tuple(max(0, k - extent) for k in k_sizes),
        np.cumsum((0, *k_sizes[:-1])),
        q.device,
    )
    out, lse = flash_attn_varlen_func(
        _SelectRows.apply(q[0], qi),
        _SelectRows.apply(k[0], ki),
        _SelectRows.apply(v[0], ki),
        cu_seqlens_q=_offsets(far_q, q.device),
        cu_seqlens_k=_offsets(far_k, q.device),
        max_seqlen_q=max(512, *far_q),
        max_seqlen_k=max(512, *far_k),
        causal=True,
        disable_scheduler_metadata=True,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        return_lse=True,
    )

    def restore(x: Tensor, fill: float) -> Tensor:
        return x.new_full((q.size(1), *x.shape[1:]), fill).index_copy_(0, qi, x)[None]

    return restore(out, 0.0), restore(lse.T, -torch.inf)


@torch.compile(fullgraph=True, dynamic=True)
def _merge_attention(
    near: Tensor, near_lse: Tensor, far: Tensor, far_lse: Tensor
) -> tuple[Tensor, Tensor]:
    # Normalize the disjoint key ranges jointly. Both LSEs must carry gradients.
    total = torch.logaddexp(near_lse, far_lse)
    merged = (
        near * (near_lse - total).exp()[..., None]
        + far * (far_lse - total).exp()[..., None]
    )
    return merged.to(near.dtype), total


def relative_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    relative: Tensor,
    bank: Tensor,
    positions: Tensor,
    *,
    window: int | None,
    context_parallel: ContextShard | None = None,
    max_local_tokens: int | None = None,
    documents: tuple[int, ...] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return local [B,T,H,D] output and differentiable [B,T,H] log normalizers.

    Global attention needs the document lengths to split off distant keys.
    """
    if context_parallel is not None and context_parallel.group.size() > 1:
        cp = context_parallel
        lengths = cp.contiguous_lengths
        rank = cp.group.rank()
        ((span, pairs),) = query_regions(
            lengths, rank, cp.sequence_layout, documents, window, kv_alignment=128
        )
        if window is not None and 1 < window < sum(lengths):
            exchange = HaloExchange(cp, window - 1 + 127)
            key, value = exchange.window_kv(key, value)
            visible = span[1] - span[0]
            key, value = key[:, -visible:], value[:, -visible:]
        else:
            key, value = gather_kv(
                key, value, lengths, cp.sequence_layout, (span,), cp.group, fused=True
            )
    else:
        pairs = tuple((n, n) for n in documents or ())
    # The same document can arrive as a row or as part of a packed sequence.
    batch, tokens = query.shape[:2]
    if pairs and batch > 1:
        pairs *= batch
        query, key, value, relative, positions = (
            x.flatten(0, 1)[None]
            for x in (query, key, value, relative, positions.expand(batch, tokens))
        )
    out, lse = _packed_attention(
        query, key, value, relative, bank, positions, window, pairs, max_local_tokens
    )
    return out.reshape(batch, tokens, *out.shape[2:]), lse.reshape(batch, tokens, -1)


def _packed_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    relative: Tensor,
    bank: Tensor,
    positions: Tensor,
    window: int | None,
    pairs: tuple[tuple[int, int], ...],
    max_local_tokens: int | None,
) -> tuple[Tensor, Tensor]:
    """Split global attention into the learned window and its causal prefix."""
    if window is None and not pairs:
        raise ValueError("Global relative attention requires document lengths")
    qs, ks = zip(*pairs, strict=True) if pairs else ((), ())
    if pairs and (min(qs) < 1 or sum(qs) != query.size(1) or sum(ks) != key.size(1)):
        raise ValueError("Document lengths must cover the query and key rows")
    rank, extent = bank.shape
    if extent < 128 or extent % 64 or window not in (None, extent):
        raise ValueError(
            "The relative window must match the bank width, a multiple of 64 >= 128"
        )
    if (
        not (query.ndim == key.ndim == 4 and query.size(-1) == key.size(-1) == 128)
        or key.shape != value.shape
        or key.size(0) != query.size(0)
        or min(*query.shape, key.size(2), rank) < 1
        or query.size(2) % key.size(2)
        or relative.shape != (*query.shape[:-1], rank)
    ):
        raise ValueError(
            "Relative attention requires compatible 128-wide Q/K/V heads and relative projections"
        )
    if (
        not query.is_cuda
        or positions.device != query.device
        or not all(
            x.device == query.device and x.dtype == torch.bfloat16
            for x in (query, key, value, relative, bank)
        )
    ):
        raise ValueError(
            "Relative attention requires BF16 projections and bank on the same CUDA device as positions"
        )
    far = None
    if window is None and max(ks) > extent:
        far = _distant_attention(query, key, value, pairs, extent)
        near = _window_pairs(pairs, extent)
        if near != pairs:
            ends = np.cumsum(ks)
            ks = tuple(k for _, k in near)
            index = _indices(ks, ends - ks, query.device)
            key, value = (_SelectRows.apply(x[0], index)[None] for x in (key, value))
            pairs = near
    # FA4 accepts independent query and key offsets. The dense window
    # kernels need matching columns and a fixed tile origin per document.
    # Keep the forward algorithm independent of the packed workspace size.
    restore = None
    if pairs:
        fa4 = (
            torch.cuda.get_device_capability(query.device)[0] == 10
            and extent & (extent - 1) == 0
            and rank == 16
            and not bank.requires_grad
        )
        if fa4:
            # Use physical positions for lag rotation, including padded rows.
            idx = torch.arange(query.size(1), device=query.device, dtype=torch.int32)
            ends = _offsets(qs, query.device)[1:]
            offsets = ends - torch.tensor(ks, device=query.device, dtype=torch.int32)
            positions = (
                idx - offsets.index_select(0, torch.searchsorted(ends, idx, right=True))
            )[None]
        elif len(pairs) > 1 or qs != ks:
            aligned = tuple((k + 127) // 128 * 128 for k in ks)
            starts = np.cumsum((0, *aligned[:-1]))
            restore = _indices(qs, starts + np.asarray(ks) - qs, query.device)
            kv = _indices(ks, starts, query.device)

            def pad(x: Tensor, rows: Tensor) -> Tensor:
                return x.new_zeros(1, sum(aligned), *x.shape[2:]).index_copy_(
                    1, rows, x
                )

            query, relative, positions = (
                pad(x, restore) for x in (query, relative, positions)
            )
            key, value = pad(key, kv), pad(value, kv)
        if not fa4:
            pairs = ()
    mask = positions.expand(query.shape[:2]).int().contiguous()
    out, lse = _local_attention(
        query, key, value, relative, bank, mask, max_local_tokens, pairs
    )
    if restore is not None:
        out, lse = out.index_select(1, restore), lse.index_select(1, restore)
    return (out, lse) if far is None else _merge_attention(out, lse, *far)


def _local_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    relative: Tensor,
    bank: Tensor,
    mask: Tensor,
    max_local_tokens: int | None,
    pairs: tuple[tuple[int, int], ...],
) -> tuple[Tensor, Tensor]:
    from .window import RelativeWindow

    def attend(q: Tensor, k: Tensor, v: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
        rows = r.contiguous().view(-1, r.size(-1))
        return RelativeWindow.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), rows, bank, mask, pairs
        )

    # The window kernel reuses its bias storage and releases it between
    # calls. Group heads to avoid splitting and copying each Q/K/V tensor.
    groups = key.size(2)
    heads_per_group = query.size(2) // groups
    # Keep the group count stable across packs within the configured capacity.
    tokens = max(query.size(1), max_local_tokens or 0)
    elements = query.size(0) * tokens * heads_per_group * bank.size(1)
    chunk = max(1, 2**31 // elements)
    if groups <= chunk:
        return attend(query, key, value, relative)
    # Balance the groups across calls to avoid compiling an extra head count
    # when equal splits fit the same workspace budget.
    calls = (groups + chunk - 1) // chunk
    chunk = (groups + calls - 1) // calls
    split = chunk * heads_per_group
    parts = [
        attend(q, k, v, r)
        for q, k, v, r in zip(
            query.split(split, 2),
            key.split(chunk, 2),
            value.split(chunk, 2),
            relative.split(split, 2),
            strict=True,
        )
    ]
    output, lse = zip(*parts, strict=True)
    return torch.cat(output, dim=2), torch.cat(lse, dim=2)
