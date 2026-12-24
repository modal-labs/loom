"""Select compressed key positions for sparse latent attention."""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from .index_fp8 import fp8_scorer
from .index_quant import unpack_index_keys


@triton.jit
def _rotate_hadamard(
    X: tl.tensor,
    Table: tl.tensor,
    Out: tl.tensor,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROTARY: tl.constexpr,
    STAGES: tl.constexpr,
    SCALE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    # Rotary pairs are adjacent on input. The transform takes the real
    # components first, then imaginary components, then unrotated channels.
    pair = col % (ROTARY // 2)
    base = row.to(tl.int64) * WIDTH
    a = tl.load(X + base + tl.where(col < ROTARY, 2 * pair, col)).to(tl.float32)
    b = tl.load(X + base + 2 * pair + 1, col < ROTARY, 0.0).to(tl.float32)
    pos = row // HEADS * ROTARY + 2 * pair
    cos = tl.load(Table + pos, col < ROTARY, 1.0)
    sin = tl.load(Table + pos + 1, col < ROTARY, 0.0)
    z = tl.where(
        (col >= ROTARY // 2) & (col < ROTARY), a * sin + b * cos, a * cos - b * sin
    )
    z = z.to(tl.bfloat16).to(tl.float32)
    for stage in tl.static_range(STAGES):
        other = tl.gather(z, col ^ (1 << stage), axis=0)
        z = tl.where((col & (1 << stage)) == 0, z + other, other - z)
    tl.store(Out + base + col, z * SCALE)


def rotate_hadamard(x: Tensor, table: Tensor) -> Tensor:
    """Apply leading interleaved RoPE and a normalized FP32 Hadamard per index head."""
    width, rotary = x.size(-1), table.size(-1)
    assert width & (width - 1) == 0 and 0 < rotary <= width and rotary % 2 == 0
    assert x.dtype == torch.bfloat16 and table.dtype == torch.float32
    rows = x.numel() // width
    if not rows:
        return x
    if table.ndim != 2 or not table.size(0) or rows % table.size(0):
        raise ValueError("The rotary table needs one row per token")
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _rotate_hadamard[(rows,)](
        x.contiguous(),
        table.contiguous(),
        out,
        rows // table.size(0),
        width,
        rotary,
        width.bit_length() - 1,
        width**-0.5,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


def _blocks(scores: Tensor, size: int) -> Tensor:
    if pad := -scores.size(1) % size:
        scores = F.pad(scores, (0, pad), value=-torch.inf)
    return scores.unflatten(1, (-1, size))


def _block_scores(scores: Tensor, lengths: Tensor, size: int) -> Tensor:
    # The newest block may only contain a single visible key. Always give
    # it a place among the candidates, even if its score is low.
    maxima = _blocks(scores, size).amax(-1)
    block = torch.arange(maxima.size(1), device=scores.device, dtype=torch.int32)
    return maxima.masked_fill_(block == ((lengths - 1) // size)[:, None], torch.inf)


def _compact(
    scores: Tensor, lengths: Tensor, candidates: Tensor, size: int
) -> tuple[Tensor, Tensor]:
    # Blocks are in position order. Only the pinned last block can be
    # partial, so every dropped block removes exactly 'size' keys.
    dropped = ((lengths + size - 1) // size - candidates.size(1)).clamp_min_(0)
    slots = candidates.clamp_min(0).unsqueeze(-1).expand(-1, -1, size)
    return _blocks(scores, size).gather(1, slots).flatten(1), lengths - dropped * size


def _topk(scores: Tensor, lengths: Tensor, count: int) -> Tensor:
    from cudnn.deepseek_sparse_attention import indexer_top_k_wrapper

    # A one-token CP suffix can have a padded TMA row stride even though
    # PyTorch considers it contiguous. Top-K requires the exact row pitch.
    if scores.size(0) == 1:
        scores = scores[0].unsqueeze(0)
    # The deterministic radix selection returns IDs in position order and
    # breaks score ties in favor of the earlier position.
    return indexer_top_k_wrapper(
        scores, lengths, top_k=count, return_val=False, deterministic=True
    )["indices"]


@torch.no_grad()
def select_indices(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    *,
    ratio: int,
    ranges: tuple[tuple[int, int], ...],
    key_lengths: tuple[int, ...] = (),
    topk: int = 512,
    candidate_blocks: Tensor | None = None,
    produce_candidates: bool = False,
    block_size: int = 8,
    topk_blocks: int = 2048,
) -> tuple[Tensor, Tensor | None]:
    """Rank compressed keys for packed document-local CP ranges [start, end).

    Queries [T,H,D] and head weights [T,H] follow the ranges in order. Keys
    [S,D] contain one compressed prefix per range. E4M3 queries take keys
    from pack_index_keys and FP32 weights. IDs are document-relative
    with -1 for padding, including the optional candidate block IDs.
    """
    rows = q.size(0)
    key_lengths = key_lengths or (k.size(0),)
    if ratio <= 0 or any(
        not 0 <= lo <= hi or hi // ratio > n
        for (lo, hi), n in zip(ranges, key_lengths, strict=True)
    ):
        raise ValueError("The key pool must cover every visible compressed position")
    queries = tuple(hi - lo for lo, hi in ranges)
    if sum(queries) != rows or sum(key_lengths) != k.size(0):
        raise ValueError("Packed ranges must cover all queries and keys")
    # cuDNN requires 16-byte alignment. K offsets are passed directly, so
    # put them first. Q offsets and starts get fresh storage on each strip.
    cu_k, cu_q, starts = torch.tensor(
        [
            tuple(accumulate(key_lengths, initial=0)),
            tuple(accumulate(queries, initial=0)),
            (*[lo for lo, _ in ranges], 0),
        ],
        device="cpu",
        dtype=torch.int32,
    ).to(q.device, non_blocking=True)
    starts = starts[:-1]
    row = torch.arange(rows, dtype=torch.int32, device=q.device)
    segment = torch.bucketize(row, cu_q[1:], right=True)
    lengths = (row + 1 + (starts - cu_q[:-1])[segment]) // ratio
    visible = max(hi // ratio for _, hi in ranges)
    prune = produce_candidates and visible > block_size * topk_blocks
    if visible <= topk and not prune and candidate_blocks is None:
        positions = torch.arange(topk, dtype=torch.int32, device=q.device)
        return torch.where(positions < lengths[:, None], positions, -1), None

    from cudnn.deepseek_sparse_attention import indexer_forward_wrapper

    score = indexer_forward_wrapper
    if q.dtype == torch.float8_e4m3fn:
        k, scale = unpack_index_keys(k)
        if torch.cuda.get_device_capability(q.device)[0] > 9:
            score = fp8_scorer(scale, cu_k)
        else:
            # Hopper has no block-scaled MMA. Both products are exact in BF16.
            q, k = q.bfloat16(), k.bfloat16() * scale[:, None]
    selected = lengths.new_empty((rows, topk))
    candidates = lengths.new_empty((rows, topk_blocks)) if prune else None
    # Bound the score workspace to 256 MiB. Clip every document's Q range
    # to the strip and advance its causal offset by the omitted row count.
    elements = 1 << (25 if candidate_blocks is not None or prune else 26)
    step = max(1, elements // max(key_lengths))
    for lo in range(0, rows, step):
        chunk = slice(lo, lo + step)
        size = min(rows - lo, step)
        scores = score(
            q[chunk],
            k[:, None],
            weights[chunk],
            ratio=ratio,
            cu_seqlens_q=(cu_q - lo).clamp_(0, size),
            cu_seqlens_k=cu_k,
            max_seqlen_q=min(max(queries), size),
            max_seqlen_k=max(key_lengths),
            q_causal_offsets=starts + (lo - cu_q[:-1]).clamp_min_(0),
        )["scores"]
        limits = lengths[chunk]
        if candidate_blocks is not None:
            ids = candidate_blocks[chunk]
            compact, valid = _compact(scores, limits, ids, block_size)
            local = _topk(compact, valid, topk)
            block = ids.gather(1, local.clamp_min(0) // block_size)
            positions = block * block_size + local % block_size
            selected[chunk] = torch.where(local < 0, -1, positions)
        else:
            if candidates is not None:
                blocks = _block_scores(scores, limits, block_size)
                block_lengths = (limits + block_size - 1) // block_size
                candidates[chunk] = _topk(blocks, block_lengths, topk_blocks)
            selected[chunk] = _topk(scores, limits, topk)
        del scores
    return selected, candidates
