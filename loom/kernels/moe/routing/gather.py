"""Coalesced gathers for top-k route reductions. Every program owns its output."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor

from ...triton_utils import next_power_of_2


@triton.jit
def _gather_sum(
    Rows: tl.tensor,
    Inverse: tl.tensor,
    Scores: tl.tensor,
    Out: tl.tensor,
    Snapshot: tl.tensor,
    PeerPtrs: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    INVERSE_STRIDE: tl.constexpr,
    SCORE_T: tl.constexpr,
    SCORE_K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(K):
        slot = token * K + j
        row = (
            slot
            if Inverse is None
            else tl.load(Inverse + slot * INVERSE_STRIDE).to(tl.int64)
        )
        base = Rows
        if PeerPtrs is not None:
            base = tl.load(PeerPtrs + (row >> 32)).to(tl.pointer_type(tl.bfloat16))
            row = row & 0xFFFFFFFF
        value = tl.load(base + row * ROW_STRIDE + h * COL_STRIDE, h < H, 0)
        if Snapshot is not None:
            tl.store(Snapshot + slot * H + h, value, h < H)
        v = value.to(tl.float32)
        if Scores is not None:
            v *= tl.load(Scores + token * SCORE_T + j * SCORE_K).to(tl.float32)
        acc += v
    tl.store(Out + token * H + h, acc, h < H)


def gather_sum(
    rows: Tensor,
    inverse: Tensor | None,
    k: int,
    scores: Tensor | None = None,
    *,
    snapshot: Tensor | None = None,
    peer_pointers: Tensor | None = None,
) -> Tensor:
    """Reduce in router slot order, optionally pulling staged (peer, row) pairs."""
    tokens = (inverse.numel() if inverse is not None else rows.size(0)) // k
    width = rows.size(1)
    result = rows.new_empty((tokens, width))
    if tokens and width:
        block = min(next_power_of_2(width), 1024 if scores is None else 512)
        _gather_sum[(tokens, triton.cdiv(width, block))](
            rows,
            inverse,
            scores,
            result,
            snapshot,
            peer_pointers,
            width,
            k,
            *rows.stride(),
            inverse.stride(0) if inverse is not None else 0,
            *(scores.stride() if scores is not None else (0, 0)),
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return result


# Preserve the vector width of the peer reduction. Changing how many
# columns a lane loads also changes the FP32 sum tree across routes.
@triton.jit(do_not_specialize_on_alignment=["Rows"])
def _sum_gradients(
    Rows: tl.tensor,
    Out: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    route = tl.arange(0, next_power_of_2(K))
    slot = token * K + route
    valid = (route[:, None] < K) & (col[None, :] < H)
    if BLOCK == 2048:
        Rows = tl.multiple_of(Rows, 8)
    rows = tl.load(Rows + slot[:, None] * H + col[None, :], valid, 0)
    total = tl.sum(rows.to(tl.float32), axis=0)
    tl.store(Out + token * H + col, total, col < H)


def sum_gradients(rows: Tensor, k: int) -> Tensor:
    """Keep the FP32 reduction tree of trainable MXFP8 and narrow LoRA gradients."""
    tokens, width = rows.size(0) // k, rows.size(1)
    out = rows.new_empty(tokens, width)
    block = 2048 if width >= 2048 and width % 8 == 0 else 512
    _sum_gradients[(tokens, triton.cdiv(width, block))](
        rows, out, width, k, block, num_warps=8 if block == 2048 else 4
    )
    return out


@triton.jit
def _route_adjoint(
    Grad: tl.tensor,
    Rows: tl.tensor,
    Order: tl.tensor,
    Scores: tl.tensor,
    DRows: tl.tensor,
    DScores: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    GRAD_T: tl.constexpr,
    GRAD_H: tl.constexpr,
    ROW_T: tl.constexpr,
    ROW_H: tl.constexpr,
    ORDER_S: tl.constexpr,
    SCORE_T: tl.constexpr,
    SCORE_K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Order + row * ORDER_S).to(tl.int64)
    token, j = slot // K, slot % K
    h = tl.arange(0, BLOCK)
    dy = tl.load(Grad + token * GRAD_T + h * GRAD_H, h < H, 0).to(tl.float32)
    score = tl.load(Scores + token * SCORE_T + j * SCORE_K).to(tl.float32)
    tl.store(DRows + row * H + h, dy * score, h < H)
    if Rows is not None:
        value = tl.load(Rows + row * ROW_T + h * ROW_H, h < H, 0).to(tl.float32)
        tl.store(DScores + slot, tl.sum(value * dy, axis=0))


def route_adjoint(
    grad: Tensor,
    rows: Tensor | None,
    order: Tensor,
    scores: Tensor,
) -> tuple[Tensor, Tensor | None]:
    """Only the router score gradient needs the unweighted expert outputs."""
    width = grad.size(1)
    drows = grad.new_empty((order.numel(), width))
    dscores = scores.new_empty(scores.shape) if rows is not None else None
    if order.numel():
        _route_adjoint[(order.numel(),)](
            grad,
            rows,
            order,
            scores,
            drows,
            dscores,
            width,
            scores.size(1),
            *grad.stride(),
            *(rows.stride() if rows is not None else (0, 0)),
            order.stride(0),
            *scores.stride(),
            next_power_of_2(max(1, width)),
            num_warps=4 if width <= 4096 else 8,
        )
    return drows, dscores
