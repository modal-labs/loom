"""Select compressed key positions for sparse latent attention."""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...triton_utils import next_power_of_2
from .index_quant import unpack_index_keys

# A (score, position) pair takes eight bytes. Keep the same candidate
# budget as 32K queries at FlashTopK's standard 16K slots per query.
_CANDIDATE_BYTES = 4 << 30


def _blocks(scores: Tensor, size: int) -> Tensor:
    if pad := -scores.size(1) % size:
        scores = F.pad(scores, (0, pad), value=-torch.inf)
    return scores.unflatten(1, (-1, size))


def _block_scores(scores: Tensor, lengths: Tensor, size: int) -> Tensor:
    # The newest block may only contain a single visible key. Always give
    # it a place among the candidates. FlashTopK ignores nonfinite scores.
    maxima = _blocks(scores, size).amax(-1)
    block = torch.arange(maxima.size(1), device=scores.device, dtype=torch.int32)
    return maxima.masked_fill_(
        block == ((lengths - 1) // size)[:, None], torch.finfo(maxima.dtype).max
    )


def _compact(
    scores: Tensor, lengths: Tensor, candidates: Tensor, size: int
) -> tuple[Tensor, Tensor]:
    # Blocks are in position order. Only the pinned last block can be
    # partial, so every dropped block removes exactly 'size' keys.
    dropped = ((lengths + size - 1) // size - candidates.size(1)).clamp_min_(0)
    slots = candidates.clamp_min(0).unsqueeze(-1).expand(-1, -1, size)
    return _blocks(scores, size).gather(1, slots).flatten(1), lengths - dropped * size


@triton.jit
def _sort_positions(
    Ids: tl.tensor,
    Starts: tl.tensor,
    keys: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    ptr = Ids + row.to(tl.int64) * width + cols
    x = tl.load(ptr, cols < width, keys)
    ordered = tl.sort(tl.where(x < 0, keys, x))
    start = tl.load(Starts + row) if Starts is not None else 0
    tl.store(ptr, tl.where(ordered == keys, -1, ordered - start), cols < width)


def _positions(ids: Tensor, keys: int, starts: Tensor | None = None) -> Tensor:
    # FlashTopK breaks score ties by position, then returns winners in score
    # order. Reuse its output for increasing document-local IDs, padding last.
    # A row-local sort also avoids allocating an int64 permutation.
    if ids.is_cuda and ids.numel():
        rows, width = ids.shape
        block = max(2, next_power_of_2(width))
        _sort_positions[(rows,)](
            ids, starts, keys, width, block, num_warps=max(1, block // 512)
        )
        return ids
    ordered = ids.masked_fill_(ids < 0, keys).sort(dim=-1).values
    local = ordered if starts is None else ordered - starts[:, None]
    return torch.where(ordered == keys, -1, local)


def _topk(scores: Tensor, lengths: Tensor, count: int) -> Tensor:
    from flashtopk.kernels import launch

    rows, keys = scores.shape
    order = torch.arange(rows, device=scores.device, dtype=torch.int32)
    ids = lengths.new_empty((rows, count))
    values = scores.new_empty(ids.shape)
    launch.select_dense(scores, torch.zeros_like(lengths), lengths, order, values, ids)
    return _positions(ids, keys)


def _scan(
    q: Tensor, k: Tensor, weights: Tensor, scales: Tensor | None, lengths: Tensor
) -> Tensor:
    from flashtopk.kernels import launch

    # scan_dense leaves masked scores unwritten. The last visible block
    # may be partial, so its maximum must ignore those columns.
    scores = weights.new_full((q.size(0), k.size(0)), -torch.inf)
    with launch.sm90_q_scope(q):
        launch.scan_dense(
            q,
            k,
            scales,
            weights,
            torch.zeros_like(lengths),
            lengths,
            scores,
            torch.empty_like(lengths),
        )
    return scores


def _tie_capacity(heads: int, visible: int) -> int:
    """Estimate space for a bucket of tied ReLU zeros, rounded to 256 slots."""
    # With independent symmetric dot products the all-inactive mass is
    # 2**-heads. Allow a 4x margin for correlated projections, capped at
    # the entire window. This predicts workspace only. Recovery is exact.
    target = min(visible, (4 * visible) >> heads)
    return (target + 255) // 256 * 256


def _wide_selection(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    starts: Tensor,
    ends: Tensor,
    scales: Tensor | None,
    topk: int,
    capacity: int,
) -> Tensor:
    """Run FlashTopK with wider rows in a bounded candidate buffer.

    FlashTopK 0.1.1's Selector has no capacity argument. Use the same
    scan, selection and exact recovery primitives on smaller row chunks.
    """
    from flashtopk import plan
    from flashtopk.kernels import launch
    from flashtopk.kernels.selection import HEALTH_WORDS, RECOVERY_ROWS
    from flashtopk.recovery import Recovery
    from flashtopk.topk import GATE_SLACK, K_MIN, SEED_MARGIN, sample_count

    # Each candidate stores an FP32 score and an int32 position. The
    # sample and dense recovery reuse the arena before and after the scan.
    rows, keys = len(q), len(k)
    step = min(rows, max(1, _CANDIDATE_BYTES // (8 * capacity)))
    arena = weights.new_empty(max(2 * step * capacity, RECOVERY_ROWS * keys))
    recovery = Recovery(step, keys, topk, q.dtype, arena)
    health = starts.new_empty(HEALTH_WORDS, dtype=torch.int64)
    bad = starts.new_empty(RECOVERY_ROWS)
    scores = weights.new_empty((step, topk))
    indices = starts.new_empty((rows, topk))
    samples = sample_count(keys)
    seed = topk + SEED_MARGIN
    k = k.contiguous()
    for first in range(0, rows, step):
        part = slice(first, first + step)
        x, w = q[part].contiguous(), weights[part].contiguous()
        lo, hi = starts[part], ends[part]
        n = len(x)
        bounds = (starts.new_empty(n), starts.new_empty(n))
        counts = starts.new_empty(n)
        gate = (weights.new_empty(n), weights.new_empty(n), starts.new_empty(n))
        sample = arena[: n * ((samples + 3) // 4 * 4)].view(n, -1)
        values, positions = arena[: 2 * n * capacity].view(2, n, capacity).unbind()
        candidates = (values, positions.view(torch.int32), counts)
        with launch.sm90_q_scope(x):
            launch.sample_scores(
                x, k, scales, w, lo, hi, samples, sample, counts, *bounds, health
            )
            launch.seed_prep(
                sample,
                lo,
                hi,
                *bounds,
                seed,
                GATE_SLACK * topk,
                min(K_MIN, seed),
                *gate,
                counts,
            )
            if plan.adaptive_eligible(x, keys):
                # The risk of a large zero bucket arises with few active
                # heads. The pruning bound can retain those heads directly.
                qp, wp, margin, norm, _ = plan.plan_operands(
                    x, w, k, scales, lo, hi, *gate
                )
                launch.prune_scan(
                    x, qp, k, scales, norm, w, wp, margin, lo, hi, *gate, *candidates
                )
            else:
                launch.scan(x, k, scales, w, lo, hi, *gate, *candidates)
            launch.select(
                *candidates,
                lo,
                hi,
                scores[:n],
                indices[part],
                health,
                bad,
                write_scores=False,
                gate=gate,
            )
            recovery.run(
                x, k, scales, w, lo, hi, health, bad, scores[:n], indices[part]
            )
    return indices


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
    cu_k, cu_q, starts = torch.tensor(
        [
            tuple(accumulate(key_lengths, initial=0)),
            tuple(accumulate(queries, initial=0)),
            (*[lo for lo, _ in ranges], 0),
        ],
        device="cpu",
        dtype=torch.int32,
    ).to(q.device, non_blocking=True)
    row = torch.arange(rows, dtype=torch.int32, device=q.device)
    segment = torch.bucketize(row, cu_q[1:], right=True)
    lengths = (row + 1 + (starts - cu_q)[segment]) // ratio
    visible = max(hi // ratio for _, hi in ranges)
    prune = produce_candidates and visible > block_size * topk_blocks
    if visible <= topk and not prune and candidate_blocks is None:
        positions = torch.arange(topk, dtype=torch.int32, device=q.device)
        return torch.where(positions < lengths[:, None], positions, -1), None

    from flashtopk import Selector, supported
    from flashtopk.topk import MAX_TOPK, candidate_cap

    scales = None
    if q.dtype == torch.float8_e4m3fn:
        if weights.dtype != torch.float32:
            raise ValueError("FP8 indexing requires FP32 head weights")
        k, scale = unpack_index_keys(k)
        scales = scale.float()
    # Pad narrower inputs to FlashTopK's 32 heads. Zero-weight heads
    # contribute nothing to the index score.
    weights = weights.float()
    heads = q.size(1)
    if heads < 32:
        pad = 32 - heads
        q = F.pad(q, (0, 0, 0, pad))
        weights = F.pad(weights, (0, pad))
    if not supported(q, k) or weights.shape != q.shape[:2]:
        raise ValueError("Expected matching FlashTopK queries, keys and head weights")
    if not 0 < topk <= MAX_TOPK:
        raise ValueError("Invalid FlashTopK token count")
    if not prune and candidate_blocks is None:
        offsets = cu_k[segment]
        # Compiled kernels are cached independently. Scope mutable workspace
        # to this stream's call so backward can reuse the allocation.
        capacity = _tie_capacity(heads, visible)
        if rows and capacity > candidate_cap(topk, rows, len(k)):
            with torch.cuda.device(q.device):
                ids = _wide_selection(
                    q, k, weights, offsets, offsets + lengths, scales, topk, capacity
                )
        else:
            ids = Selector(topk=topk, dtype=q.dtype, device=q.device).run(
                q, k, weights, offsets, offsets + lengths, scales
            )
            assert isinstance(ids, Tensor)
        return _positions(ids, k.size(0), offsets), None

    # Some layers also select blocks for later layers. A block's maximum
    # cannot be recovered from the token winners alone. Use FlashTopK's
    # dense scan and selection kernels on bounded strips of each document.
    if not (0 < topk_blocks <= MAX_TOPK and block_size > 0):
        raise ValueError("Invalid FlashTopK token or block count")
    selected = lengths.new_full((rows, topk), -1)
    candidates = lengths.new_full((rows, topk_blocks), -1) if prune else None
    row_base = key_base = 0
    for nq, nk in zip(queries, key_lengths, strict=True):
        keys = slice(key_base, key_base + nk)
        key_base += nk
        first, row_base = row_base, row_base + nq
        if not nq or not nk:
            continue
        # At most 1 GiB of dense scores, plus the compacted positions.
        step = max(1, (1 << 28) // max(nk, topk_blocks * block_size))
        with torch.cuda.device(q.device):
            for lo in range(first, row_base, step):
                chunk = slice(lo, min(lo + step, row_base))
                limits = lengths[chunk]
                scores = _scan(
                    q[chunk].contiguous(),
                    k[keys].contiguous(),
                    weights[chunk].contiguous(),
                    None if scales is None else scales[keys],
                    limits,
                )
                if candidates is not None:
                    blocks = _block_scores(scores, limits, block_size)
                    block_lengths = (limits + block_size - 1) // block_size
                    candidates[chunk] = _topk(blocks, block_lengths, topk_blocks)
                    del blocks
                    # One block is pinned. Each omitted maximum therefore
                    # ranks behind at least topk_blocks - 1 other maxima,
                    # including ties resolved by earlier key position.
                    if topk_blocks <= topk:
                        selected[chunk] = _topk(scores, limits, topk)
                        del scores
                        continue
                    ids = candidates[chunk]
                else:
                    assert candidate_blocks is not None
                    ids = candidate_blocks[chunk]
                compact, valid = _compact(scores, limits, ids, block_size)
                local = _topk(compact, valid, topk)
                block = ids.gather(1, local.clamp_min(0) // block_size)
                positions = block * block_size + local % block_size
                selected[chunk] = torch.where(local < 0, -1, positions)
                del scores
    return selected, candidates
