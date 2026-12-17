"""Packed grouped-query attention with a learned query-relative bias."""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention.flex_attention import (
    AuxOutput,
    AuxRequest,
    BlockMask,
    FlexKernelOptions,
    flex_attention,
)
from torch.utils.checkpoint import checkpoint

from loom.parallelism import ContextShard

from ...autograd import Function, FunctionCtx
from ..cp_exchange import HaloExchange
from ..cp_gather import GatherKV, query_regions
from ..fa4 import _offsets


def _block_mask(positions: Tensor, window: int | None, prefix: int = 0) -> BlockMask:
    """Band of visible blocks for each query, transposed for the KV adjoint.

    The first visible key is monotone across token positions, including at
    document boundaries. Only the first query in each block is needed to find
    the left edge. No token-by-token matrix is constructed.
    """
    block = 128
    tokens = positions.size(1)
    keys = prefix + tokens

    columns = torch.arange(
        prefix, keys, block, device=positions.device, dtype=torch.int32
    )
    distance = positions.int()
    if window is not None:
        distance = distance.clamp_max(window - 1)
    first = (columns - distance[:, ::block]) // block
    # The first local query can fall inside a key tile. The last visible key
    # then lies in the next tile, except possibly for the partial final row.
    last = (columns + block - 1).clamp_max(keys - 1) // block
    tiles = torch.arange(
        (keys + block - 1) // block, device=positions.device, dtype=torch.int32
    )
    start = (tiles - (prefix + block - 1) // block).clamp_min(0)
    end = torch.searchsorted(
        first,
        tiles.expand(positions.size(0), -1).contiguous(),
        right=True,
        out_int32=True,
    )
    # Include a partial tile at either end of a sliding window.
    offsets = tiles if window is None else tiles[: 2 + (window + block - 2) // block]

    def visible(batch: Tensor, head: Tensor, query: Tensor, key: Tensor) -> Tensor:
        lag = prefix + query - key
        return (lag >= 0) & (lag <= distance[batch, query])

    return BlockMask(
        seq_lengths=(tokens, keys),
        kv_num_blocks=(last - first + 1)[:, None],
        kv_indices=first[:, None, :, None] + offsets,
        q_num_blocks=(end - start)[:, None],
        q_indices=start.expand_as(end)[:, None, :, None] + offsets[: columns.numel()],
        full_kv_num_blocks=None,
        full_kv_indices=None,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(block, block),
        mask_mod=visible,
    )


_flex = torch.compile(flex_attention, fullgraph=True, dynamic=True)
# Leave room for the relative-bias gradient in each backward tile. The
# documented backward-only prefixes are missing from PyTorch's TypedDict.
_OPTIONS = cast(
    FlexKernelOptions,
    {
        "BACKEND": "TRITON",
        "BLOCKS_ARE_CONTIGUOUS": True,
        "bwd_BLOCK_M1": 32,
        "bwd_BLOCK_N1": 64,
        "bwd_BLOCK_M2": 64,
        "bwd_BLOCK_N2": 32,
        "bwd_num_warps": 4,
        "bwd_num_stages": 2,
    },
)


def _attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    relative: Tensor,
    bank: Tensor,
    mask: BlockMask | Tensor,
    pairs: tuple[tuple[int, int], ...] = (),
) -> tuple[Tensor, Tensor]:
    # One contiguous row per (query, head), indexed by *distance*, not key.
    rows = relative.contiguous().view(-1, relative.size(-1))
    if isinstance(mask, Tensor):
        from .relative_window import RelativeWindow

        return RelativeWindow.apply(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            rows,
            bank,
            mask,
            pairs,
        )
    extent = bank.size(-1)
    bias = (rows @ bank).view(*relative.shape[:-1], extent)
    prefix = key.size(1) - query.size(1)

    def add_bias(
        score: Tensor, batch: Tensor, head: Tensor, i: Tensor, j: Tensor
    ) -> Tensor:
        lag = prefix + i - j
        offset = bias[batch, i, head, lag % extent]
        return torch.where((lag >= 0) & (lag < extent), score + offset.float(), score)

    # Head slices have different storage offsets, and checkpoint replay
    # detaches their bases. Give Dynamo the same layout on every invocation.
    out, aux = _flex(
        query.contiguous().transpose(1, 2),
        key.contiguous().transpose(1, 2),
        value.contiguous().transpose(1, 2),
        score_mod=add_bias,
        block_mask=mask,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options=_OPTIONS,
    )
    assert isinstance(aux, AuxOutput) and aux.lse is not None
    return out.transpose(1, 2), aux.lse.transpose(1, 2)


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
    """Return local [B,T,H,D] output and differentiable [B,T,H] log normalizers."""
    pairs = tuple((n, n) for n in documents or ())
    if context_parallel is not None and context_parallel.group.size() > 1:
        cp = context_parallel
        lengths = cp.contiguous_lengths
        # Every peer must enter the adjoint even if its own K/V are frozen.
        if torch.is_grad_enabled() and not (key.requires_grad or value.requires_grad):
            key = key.detach().requires_grad_()
        rank = cp.group.rank()
        documents = cp.packed.physical_lengths if cp.packed is not None else None
        ((span, pairs),) = query_regions(
            lengths, rank, cp.sequence_layout, documents, window, kv_alignment=128
        )
        if window is not None and 1 < window < sum(lengths):
            exchange = HaloExchange(cp, window - 1 + 127)
            key, value = exchange.window_kv(key, value)
            visible = span[1] - span[0]
            key, value = key[:, -visible:], value[:, -visible:]
        else:
            key, value = GatherKV.apply(
                key, value, lengths, cp.sequence_layout, (span,), cp.group, True
            )
    extent = bank.size(-1)
    far = None
    if window is None and query.is_cuda and query.size(0) == 1 and pairs:
        if any(kn > extent for _, kn in pairs):
            far = _distant_attention(query, key, value, pairs, extent)
        window = extent
        near = _window_pairs(pairs, extent)
        if near != pairs:
            ends = np.cumsum([k for _, k in pairs])
            visible = tuple(k for _, k in near)
            index = _indices(visible, ends - visible, query.device)
            key, value = (_SelectRows.apply(x[0], index)[None] for x in (key, value))
            pairs = near
    # FA4 accepts independent query and key offsets. The dense window
    # kernels need matching columns and a fixed tile origin per document.
    restore = None
    if pairs and query.size(0) == 1:
        qs, ks = zip(*pairs, strict=True)
        fa4 = (
            query.is_cuda
            and torch.cuda.get_device_capability(query.device)[0] == 10
            and window == extent
            and extent >= 128
            and extent & (extent - 1) == 0
            and query.size(-1) == key.size(-1) == 128
            and query.dtype == torch.bfloat16
            and bank.size(0) == 16
            and not bank.requires_grad
        )
        if fa4:
            from .relative_fa4_backward import supports_relative_fa4_backward

            fa4 = supports_relative_fa4_backward(query, bank, qs)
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
    else:
        pairs = ()
    out, lse = _local_attention(
        query,
        key,
        value,
        relative,
        bank,
        positions,
        window,
        max_local_tokens,
        pairs,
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
    positions: Tensor,
    window: int | None,
    max_local_tokens: int | None,
    pairs: tuple[tuple[int, int], ...] = (),
) -> tuple[Tensor, Tensor]:
    # The window kernel covers one 64-column tile at a time. Other layouts
    # use the sparse Flex mask.
    if (
        query.is_cuda
        and window == bank.size(1)
        and window >= 128
        and window % 64 == 0
        and query.size(-1) == key.size(-1) == 128
        and key.shape == value.shape
        and key.size(0) == query.size(0)
        and query.size(2) % key.size(2) == 0
        and relative.shape[:-1] == query.shape[:-1]
        and all(x.dtype == torch.bfloat16 for x in (query, key, value, relative, bank))
    ):
        mask = positions.expand(query.shape[:2]).int().contiguous()
    else:
        mask = _block_mask(positions, window, key.size(1) - query.size(1))
    # The window kernel reuses its bias storage and releases it between
    # calls. Group heads to avoid splitting and copying each Q/K/V tensor.
    # Flex also materializes bias gradients, so keep its chunks smaller.
    groups = key.size(2)
    heads_per_group = query.size(2) // groups
    # Plan against the configured capacity so varying packed lengths do not
    # change the head count, which FlexAttention specializes at compile time.
    tokens = max(query.size(1), max_local_tokens or 0)
    elements = query.size(0) * tokens * heads_per_group * bank.size(1)
    budget = 2**31 if isinstance(mask, Tensor) else 2**28
    chunk = max(1, budget // elements)
    if groups <= chunk:
        return _attend(query, key, value, relative, bank, mask, pairs)
    # Balance the groups across calls to avoid compiling an extra head count
    # when equal splits fit the same workspace budget.
    calls = (groups + chunk - 1) // chunk
    chunk = (groups + calls - 1) // calls
    split = chunk * heads_per_group
    parts = [
        _attend(q, k, v, r, bank, mask, pairs)
        if isinstance(mask, Tensor)
        else checkpoint(
            _attend,
            q,
            k,
            v,
            r,
            bank,
            mask,
            use_reentrant=False,
            preserve_rng_state=False,
        )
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
