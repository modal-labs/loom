"""Select the highest scoring Qwen sparse attention groups in bounded workspace."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..triton_utils import next_power_of_2


@triton.jit(do_not_specialize=["rows", "groups"])
def _qsa_scores(
    q: tl.tensor,
    k: tl.tensor,
    scores: tl.tensor,
    rows: int,
    groups: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
) -> None:
    # Fuse ReLU and head reduction into the GEMM, retaining one FP32 score
    # per group. The common positive attention scale cannot change its rank.
    qid = tl.program_id(0) * (M * HEADS) + tl.arange(0, M * HEADS)
    col = tl.program_id(1) * N + tl.arange(0, N)
    d = tl.arange(0, DIM)
    queries = tl.load(
        q + qid[:, None] * DIM + d[None, :], qid[:, None] < rows * HEADS, 0.0
    )
    keys = tl.load(k + col[:, None] * DIM + d[None, :], col[:, None] < groups, 0.0)
    dots = tl.dot(queries, tl.trans(keys))
    value = tl.sum(tl.maximum(tl.reshape(dots, (M, HEADS, N)), 0.0), 1)
    row = tl.program_id(0) * M + tl.arange(0, M)
    tl.store(
        scores + row[:, None] * groups + col[None, :],
        value,
        (row[:, None] < rows) & (col[None, :] < groups),
    )


@triton.jit(do_not_specialize=["groups", "prefix", "words"])
def _qsa_topk(
    scores: tl.tensor,
    flags: tl.tensor,
    groups: int,
    prefix: int,
    words: int,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    INDICES: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    group = tl.arange(0, BLOCK)
    complete = (row + prefix + 1) // 4
    score = tl.load(scores + row * groups + group, group < groups, 0.0)
    # Nonnegative FP32 scores sort in integer order. Find the largest
    # threshold retaining at least K groups, then break ties in key order.
    code = tl.where(group < complete, score.to(tl.int32, bitcast=True), -1)
    threshold = tl.full((), 0, tl.int32)
    bit = tl.full((), 30, tl.int32)
    count = complete
    # A prefix of the score bits usually identifies exactly K winners.
    # Only equal scores at the boundary require the final prefix sum.
    while (bit >= 0) & (count > K):
        pivot = threshold | (1 << bit)
        above = tl.sum((code >= pivot).to(tl.int32), 0)
        threshold = tl.where(above >= K, pivot, threshold)
        count = tl.where(above >= K, above, count)
        bit -= 1
    keep = code >= threshold
    if count > K:
        ties = (code == threshold).to(tl.int32)
        needed = tl.sum(ties, 0) - (count - K)
        keep = (code > threshold) | (
            (code == threshold) & (tl.cumsum(ties, 0) <= needed)
        )
    # The last partially visible group is outside the budget.
    if INDICES:
        # Put the tail first. Even the first query now has a valid softmax tile.
        if (prefix + row + 1) % 4 != 0:
            tl.store(flags + row * words, complete)
        rank = tl.cumsum(keep.to(tl.int32), 0)
        tl.store(flags + row * words + rank, group, keep)
    else:
        # FA4 removes future keys in the final group. Bits beyond BLOCK
        # remain set, so a tail at exactly BLOCK is visible too.
        bits = (keep | (group == complete)).to(tl.int32) << (group & 31)
        packed = tl.sum(tl.reshape(bits, (BLOCK // 32, 32)), 1)
        word = tl.arange(0, BLOCK // 32)
        tl.store(flags + row * words + word, packed, word < words)


def select_groups(
    q: Tensor,
    keys: Tensor,
    flags: Tensor,
    prefix: int,
    budget: int,
    *,
    indices: bool = False,
) -> None:
    """Write four-token groups into a buffer initially filled with -1.

    Emit compact group IDs for sparse gathers or bitmasks for FA4. For
    bitmasks early causal rows already have every visible bit set.
    """
    assert q.is_contiguous() and keys.is_contiguous() and flags.is_contiguous()
    rows, heads, dim = q.shape
    assert not indices or flags.size(1) == budget + 1
    first = 0 if indices else max(0, 4 * (budget + 1) - 1 - prefix)
    # Strip the query axis to cap scratch at 128 MiB independent of context.
    chunk = min(rows - first, (32 << 20) // keys.size(0))
    scores = q.new_empty((chunk, keys.size(0)), dtype=torch.float32)
    for start in range(first, rows, chunk):
        n = min(chunk, rows - start)
        groups = (prefix + start + n) // 4
        _qsa_scores[(triton.cdiv(n, 32), triton.cdiv(groups, 128))](
            q[start:], keys, scores, n, groups, heads, dim, 32, 128
        )
        block = max(1024, next_power_of_2(groups))
        _qsa_topk[(n,)](
            scores,
            flags[start:],
            groups,
            prefix + start,
            flags.size(1),
            budget,
            block,
            indices,
            num_warps=16 if block <= 32768 else 32,
        )
