"""Selected log probabilities with a split online softmax over vocabulary tiles.

This provides a speed-of-light (~7 TB/s on B200) kernel to produce target
logprobs while remaining numerically stable. It avoids the common "softmax
collapse" bug while running at fp32 precision.

The dense logprob tensor is never materialized. Supports score centering.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from .autograd import Function, FunctionCtx
from .triton_utils import next_power_of_2


@triton.jit
def _logprobs_extract_tile(
    logits: tl.tensor,
    peaks: tl.tensor,
    tails: tl.tensor,
    stride: tl.constexpr,
    vocab: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK: tl.constexpr,
    SOFTCAP: tl.constexpr,
    LOGIT_SCALE: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    row = tile // tiles
    j = tl.arange(0, BLOCK)
    col = tile % tiles * BLOCK + j
    z = tl.load(
        logits + row.to(tl.int64) * stride + col, col < vocab, other=-float("inf")
    ).to(tl.float32)
    if LOGIT_SCALE != 1.0:
        z = z * LOGIT_SCALE
    if SOFTCAP is not None:
        z = SOFTCAP * libdevice.tanh(z / SOFTCAP)
    if SOFTCAP is not None or LOGIT_SCALE != 1.0:
        z = tl.where(col < vocab, z, -float("inf"))
        # The head owns the logits. Reuse them for selected columns
        # and the derivative instead of retaining a second vocabulary tensor.
        tl.store(logits + row.to(tl.int64) * stride + col, z, col < vocab)
    peak = tl.max(z, 0)
    # Omit exactly one maximum, including when there are ties. Never add
    # a small tail to 1 and then try to recover it by subtraction.
    ties = tl.sum((z == peak).to(tl.int32), 0) - 1
    tail = tl.sum(tl.where(z == peak, 0.0, tl.exp(z - peak)), 0) + ties
    tl.store(peaks + tile, peak)
    tl.store(tails + tile, tail)


@triton.jit
def _logprobs_extract(
    logits: tl.tensor,
    targets: tl.tensor,
    peaks: tl.tensor,
    tails: tl.tensor,
    out: tl.tensor,
    stats: tl.tensor,
    stride: tl.constexpr,
    vocab: tl.constexpr,
    tiles: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    maxima = tl.load(peaks + row * tiles + j, j < tiles, other=-float("inf"))
    sums = tl.load(tails + row * tiles + j, j < tiles, other=0.0)
    peak, index = tl.max(maxima, 0, return_indices=True)
    # Merge partial normalizers in the row maximum's frame. Only the
    # winning tile keeps its leading 1 implicit.
    tail = tl.sum(tl.where(j == index, sums, (1.0 + sums) * tl.exp(maxima - peak)), 0)
    inv = 1.0 / (1.0 + tail)
    tl.store(stats + 3 * row, peak)
    tl.store(stats + 3 * row + 1, inv)
    tl.store(stats + 3 * row + 2, tail * inv)
    k = tl.arange(0, BK)
    idx = row * K + k
    label = tl.load(targets + idx, k < K, other=-100)
    valid = (label >= 0) & (label < vocab)
    z = tl.load(logits + row.to(tl.int64) * stride + label, valid, other=0.0).to(
        tl.float32
    )
    value = (z - peak) - libdevice.log1p(tail)
    tl.store(out + idx, tl.where(valid, value, 0.0), k < K)


@triton.jit
def _logprobs_extract_backward(
    logits: tl.tensor,
    targets: tl.tensor,
    stats: tl.tensor,
    upstream: tl.tensor,
    grad: tl.tensor,
    stride: tl.constexpr,
    grad_width: tl.constexpr,
    vocab: tl.constexpr,
    tiles: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BLOCK: tl.constexpr,
    SOFTCAP: tl.constexpr,
    LOGIT_SCALE: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    row = tile // tiles
    col = tile % tiles * BLOCK + tl.arange(0, BLOCK)
    peak = tl.load(stats + 3 * row)
    inv = tl.load(stats + 3 * row + 1)
    z = tl.load(
        logits + row.to(tl.int64) * stride + col, col < vocab, other=-float("inf")
    ).to(tl.float32)
    p = tl.exp(z - peak) * inv
    if K == 1:
        g = tl.load(upstream + row)
        target = tl.load(targets + row)
        complement = tl.where(z == peak, tl.load(stats + 3 * row + 2), 1.0 - p)
        dx = tl.where(target == -100, 0.0, tl.where(col == target, complement, -p) * g)
    else:
        j = tl.arange(0, BK)
        ids = tl.load(targets + row * K + j, j < K, other=-100)
        weights = tl.load(upstream + row * K + j, j < K, other=0.0)
        dx = -p * tl.sum(tl.where(ids == -100, 0.0, weights), 0)
    if SOFTCAP is not None:
        dx *= 1.0 - (z / SOFTCAP) * (z / SOFTCAP)
    dx *= LOGIT_SCALE
    # The head may request an aligned GEMM adjoint. The masked load yields
    # -inf, so explicitly clear padding after the softcap derivative.
    if grad_width != vocab:
        dx = tl.where(col < vocab, dx, 0.0)
    tl.store(grad + row.to(tl.int64) * grad_width + col, dx, col < grad_width)


@triton.jit
def _logprobs_extract_selected_gradients(
    logits: tl.tensor,
    targets: tl.tensor,
    stats: tl.tensor,
    upstream: tl.tensor,
    grad: tl.tensor,
    stride: tl.constexpr,
    grad_width: tl.constexpr,
    vocab: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    SOFTCAP: tl.constexpr,
    LOGIT_SCALE: tl.constexpr,
) -> None:
    # Fix only the K selected columns. One writer per distinct ID gives a
    # deterministic sum for repeated targets without atomics or a [T,K,D] mask.
    i = tl.program_id(0)
    row = i // K
    label = tl.load(targets + i)
    j = tl.arange(0, BK)
    ids = tl.load(targets + row * K + j, j < K, other=-100)
    same = ids == label
    if (
        (label >= 0)
        & (label < vocab)
        & (tl.sum((same & (j < i % K)).to(tl.int32), 0) == 0)
    ):
        weights = tl.load(upstream + row * K + j, j < K, other=0.0)
        own = tl.sum(tl.where(same, weights, 0.0), 0)
        other = tl.sum(tl.where((ids != -100) & ~same, weights, 0.0), 0)
        z = tl.load(logits + row.to(tl.int64) * stride + label).to(tl.float32)
        peak = tl.load(stats + 3 * row)
        p = tl.exp(z - peak) * tl.load(stats + 3 * row + 1)
        complement = tl.where(z == peak, tl.load(stats + 3 * row + 2), 1.0 - p)
        dx = own * complement - other * p
        if SOFTCAP is not None:
            dx *= 1.0 - (z / SOFTCAP) * (z / SOFTCAP)
        tl.store(grad + row.to(tl.int64) * grad_width + label, dx * LOGIT_SCALE)


# Only the grid grows with T. Keep each row's reduction order independent
# of batch length, including the short final head chunk.
_FORWARD_BLOCK = 4096
_BACKWARD_BLOCK = 2048


def _logprobs(
    logits: Tensor,
    labels: Tensor,
    out: Tensor,
    *,
    softcap: float | None = None,
    logit_scale: float = 1.0,
) -> Tensor:
    rows, vocab = logits.shape
    k = labels.size(1)
    if not rows:
        return out.new_empty((0, 3))
    tiles = triton.cdiv(vocab, _FORWARD_BLOCK)
    peaks, tails = out.new_empty((2, rows, tiles)).unbind()
    stats = out.new_empty((rows, 3))
    _logprobs_extract_tile[(rows * tiles,)](
        logits,
        peaks,
        tails,
        logits.stride(0),
        vocab,
        tiles,
        _FORWARD_BLOCK,
        softcap,
        logit_scale,
        num_warps=2,
    )
    _logprobs_extract[(rows,)](
        logits,
        labels,
        peaks,
        tails,
        out,
        stats,
        logits.stride(0),
        vocab,
        tiles,
        k,
        next_power_of_2(tiles),
        next_power_of_2(k),
        num_warps=1,
    )
    return stats


def _adjoint(
    logits: Tensor,
    labels: Tensor,
    stats: Tensor,
    upstream: Tensor,
    grad: Tensor,
    *,
    softcap: float | None = None,
    logit_scale: float = 1.0,
) -> None:
    rows, vocab = logits.shape
    k = labels.size(1)
    if not rows:
        return
    tiles = triton.cdiv(grad.size(1), _BACKWARD_BLOCK)
    _logprobs_extract_backward[(rows * tiles,)](
        logits,
        labels,
        stats,
        upstream,
        grad,
        logits.stride(0),
        grad.size(1),
        vocab,
        tiles,
        k,
        next_power_of_2(k),
        _BACKWARD_BLOCK,
        softcap,
        logit_scale,
    )
    if k > 1:
        _logprobs_extract_selected_gradients[(rows * k,)](
            logits,
            labels,
            stats,
            upstream,
            grad,
            logits.stride(0),
            grad.size(1),
            vocab,
            k,
            next_power_of_2(k),
            softcap,
            logit_scale,
            num_warps=1,
        )


class _Extract(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, logits: Tensor, targets: Tensor) -> Tensor:
        out = logits.new_empty(targets.shape, dtype=torch.float32)
        with torch.cuda.device(logits.device):
            stats = _logprobs(logits, targets, out)
        ctx.save_for_backward(logits, targets, stats)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: FunctionCtx, upstream: Tensor) -> tuple[Tensor, None]:
        logits, targets, stats = ctx.saved_tensors
        grad = logits.new_empty(logits.shape)
        with torch.cuda.device(logits.device):
            _adjoint(logits, targets, stats, upstream.contiguous(), grad)
        return grad, None


def logprobs_extract(logits: Tensor, target_tokens: Tensor) -> Tensor:
    """Gather FP32 log probabilities for [T,K] IDs from CUDA logits [T,D].

    The output matches target_tokens in shape and order. Repeated IDs accumulate
    gradients. -100 contributes zero value and gradient. K is intended to be small.
    Nonzero K can be used for score centering.
    """
    if (
        logits.ndim != 2
        or not logits.size(1)
        or not logits.is_cuda
        or logits.dtype != torch.float32
    ):
        raise ValueError("logits must be CUDA FP32 [T,D] with positive D")
    if (
        target_tokens.device != logits.device
        or target_tokens.ndim != 2
        or target_tokens.size(0) != logits.size(0)
        or target_tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "target_tokens must be int32 or int64 [T,K] on the logits device"
        )
    if not target_tokens.numel():
        return logits[:, :0].reshape(target_tokens.shape)
    torch._assert_async(
        (
            (target_tokens == -100)
            | ((target_tokens >= 0) & (target_tokens < logits.size(1)))
        ).all(),
        "invalid logprob target",
    )
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    return _Extract.apply(logits, target_tokens.contiguous())
