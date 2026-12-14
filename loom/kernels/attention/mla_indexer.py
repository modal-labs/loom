"""Select compressed key positions for sparse latent attention."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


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
    start: int,
    topk: int = 512,
    candidate_blocks: Tensor | None = None,
    produce_candidates: bool = False,
    block_size: int = 8,
    topk_blocks: int = 2048,
) -> tuple[Tensor, Tensor | None]:
    """Rank one document's keys for a CP slice starting at token `start`.

    Inputs are [T,H,D] queries, [S,D] keys and [T,H] scaled head weights.
    Both the selected positions and optional candidate block IDs are relative
    to this document, with -1 for padding. None means every block is eligible.
    """
    rows, width = q.size(0), k.size(0)
    if start < 0 or ratio <= 0 or (start + rows) // ratio > width:
        raise ValueError("The key pool must cover every visible compressed position")
    count = min(topk, width)
    lengths = (
        torch.arange(start + 1, start + rows + 1, dtype=torch.int32, device=q.device)
        // ratio
    )
    visible = (start + rows) // ratio
    prune = produce_candidates and visible > block_size * topk_blocks
    selected = lengths.new_empty((rows, count))
    k = k[:visible]
    first = 0
    if candidate_blocks is None and not prune:
        # Early rows keep every causal key. No score or sort is needed.
        first = min(rows, max(0, (count + 1) * ratio - 1 - start))
        if first:
            positions = torch.arange(count, dtype=torch.int32, device=q.device)
            selected[:first] = torch.where(
                positions < lengths[:first, None], positions, -1
            )
        if first == rows:
            return selected, None
        # TMA writes FP32 scores with a 16-byte aligned pitch. Pad the
        # compact keys once to avoid copying every score strip to unpad
        # it. The per-row lengths exclude the extra keys from selection.
        if pad := -visible % 4:
            k = F.pad(k, (0, 0, 0, pad))
        k = k.contiguous()

    from cudnn.deepseek_sparse_attention import indexer_forward_wrapper

    candidates = None
    if prune:
        candidates = lengths.new_empty((rows, topk_blocks))

    # cuDNN fuses QK, ReLU, the weighted head sum and the ratio-causal
    # mask. Budget 256 MiB per strip, halved for two-stage selection.
    elements = 1 << (25 if candidate_blocks is not None or prune else 26)
    step = max(1, elements // k.size(0))
    for lo in range(first, rows, step):
        chunk = slice(lo, lo + step)
        offsets = lengths.new_full((1,), start + lo)
        scores = indexer_forward_wrapper(
            q[chunk].unsqueeze(0),
            k[None, :, None],
            weights[chunk].unsqueeze(0),
            ratio=ratio,
            q_causal_offsets=offsets,
        )["scores"].squeeze(0)
        limits = lengths[chunk]
        if candidate_blocks is not None:
            ids = candidate_blocks[chunk]
            compact, valid = _compact(scores, limits, ids, block_size)
            local = _topk(compact, valid, count)
            block = ids.gather(1, local.clamp_min(0) // block_size)
            positions = block * block_size + local % block_size
            selected[chunk] = torch.where(local < 0, -1, positions)
        else:
            if candidates is not None:
                blocks = _block_scores(scores, limits, block_size)
                block_lengths = (limits + block_size - 1) // block_size
                candidates[chunk] = _topk(blocks, block_lengths, topk_blocks)
            selected[chunk] = _topk(scores, limits, count)
        del scores
    return selected, candidates
