"""Select the highest scoring Qwen sparse attention groups in bounded workspace."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..triton_utils import next_power_of_2


@triton.jit(do_not_specialize=["rows", "table_rows"])
def _qsa_prepare(
    x: tl.tensor,
    gain: tl.tensor,
    cos: tl.tensor,
    sin: tl.tensor,
    out: tl.tensor,
    rows: int,
    table_rows: int,
    eps: float,
    STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    POOL: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    token = row // HEADS
    col = tl.arange(0, DIM)[None, :]
    src = x + token * POOL * STRIDE + (row % HEADS) * DIM + col
    z = tl.load(src, row < rows, 0.0).to(tl.float32)
    if POOL > 1:
        for i in tl.static_range(1, POOL):
            z += tl.load(src + i * STRIDE, row < rows, 0.0).to(tl.float32)
        z = (z / POOL).to(tl.bfloat16).to(tl.float32)

    # Match PyTorch's four consecutive FP32 terms per lane for 128-wide
    # RMSNorm. Even a one-bit difference can change a discrete top-k.
    even, odd = tl.split(tl.reshape(z * z, (BLOCK, DIM // 2, 2)))
    a, c = tl.split(tl.reshape(even, (BLOCK, DIM // 4, 2)))
    b, d = tl.split(tl.reshape(odd, (BLOCK, DIM // 4, 2)))
    inv = tl.rsqrt(tl.sum(a + b + c + d, 1) / DIM + eps)
    weight = 1.0 + tl.load(gain + col).to(tl.float32)
    y = (z * inv[:, None] * weight).to(tl.bfloat16)

    table = (token % table_rows) * ROTARY + col
    c0 = tl.load(cos + table, col < ROTARY, 1.0)
    s0 = tl.load(sin + table, col < ROTARY, 0.0)
    partner = tl.gather(y, tl.broadcast_to(col ^ (ROTARY // 2), (BLOCK, DIM)), axis=1)
    rotated = y * c0 + tl.where(col < ROTARY // 2, -partner, partner) * s0
    tl.store(out + row * DIM + col, tl.where(col < ROTARY, rotated, y), row < rows)


def prepare_index(
    x: Tensor,
    gain: Tensor,
    eps: float,
    rotary: tuple[Tensor, Tensor],
    *,
    pool_keys: bool = False,
) -> Tensor:
    """Normalize and rotate strided [T,H,D] index queries or four-token key means."""
    tokens, heads, dim = x.shape
    cos, sin = rotary
    width = cos.size(-1)
    pool = 4 if pool_keys else 1
    assert x.dtype == cos.dtype == sin.dtype == torch.bfloat16
    assert x.stride(-1) == 1 and x.stride(-2) == dim and tokens % pool == 0
    assert cos.shape == sin.shape and cos.is_contiguous() and sin.is_contiguous()
    assert dim >= 4 and dim == next_power_of_2(dim)
    assert 2 <= width <= dim and width == next_power_of_2(width)
    out = x.new_empty((tokens // pool, heads, dim))
    rows = out.size(0) * heads
    _qsa_prepare[(triton.cdiv(rows, 4),)](
        x,
        gain,
        cos,
        sin,
        out,
        rows,
        cos.numel() // width,
        eps,
        x.stride(0),
        heads,
        dim,
        width,
        pool,
        4,
        # Round each BF16 rotary product separately.
        enable_fp_fusion=False,
    )
    return out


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
    # Search the top four exponents (2**25 codes) if they contain K
    # winners. Otherwise keep the full 31-bit range, e.g. for outliers.
    floor = tl.maximum(0, tl.max(code, 0) - ((1 << 25) - 1))
    within = tl.sum((code >= floor).to(tl.int32), 0)
    threshold = tl.where(within >= K, floor, 0)
    bit = tl.where(within >= K, 24, 30)
    count = tl.where(within >= K, within, complete)
    # Stop when the lower bound identifies exactly K winners.
    # Only equal scores at the boundary require the final prefix sum.
    while (bit >= 0) & (count > K):
        pivot = threshold + (1 << bit)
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
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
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

    Emit complete group IDs for cuDNN or bitmasks for FA4. Both paths
    handle the dense prefix and the partial final group without scoring.
    """
    assert q.is_contiguous() and keys.is_contiguous() and flags.is_contiguous()
    rows, heads, dim = q.shape
    assert not indices or flags.size(1) == budget
    first = max(0, 4 * (budget + 1) - 1 - prefix)
    if first >= rows:
        return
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
            num_warps=max(4, block // 4096) if block <= 32768 else 32,
        )
