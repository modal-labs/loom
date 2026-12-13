"""Small top-k over expert probabilities with tie handling matching CUDA topk."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _router_topk(
    probabilities: tl.tensor,
    indices: tl.tensor,
    EXPERTS: tl.constexpr,
    K: tl.constexpr,
    PAD_K: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    p = tl.load(probabilities + row * EXPERTS + expert)
    # Nonnegative FP32 probabilities sort in bit order. This also handles
    # underflow ties and all-NaN rows without undefined scatter positions.
    code = p.to(tl.uint32, bitcast=True)
    top = tl.topk(code, PAD_K)
    cutoff = tl.max(tl.where(tl.arange(0, PAD_K) == K - 1, top, 0), 0)
    # CUDA topk compacts strict winners first, then fills the remaining
    # places from tied experts. Both passes keep ascending expert order.
    above = (code > cutoff).to(tl.int32)
    tied = (code == cutoff).to(tl.int32)
    rank = tl.where(
        above != 0, tl.cumsum(above, 0), tl.sum(above, 0) + tl.cumsum(tied, 0)
    )
    tl.store(indices + row * K + rank - 1, expert, (code >= cutoff) & (rank <= K))


@triton.jit
def _scatter_scores(
    grad: tl.tensor,
    indices: tl.tensor,
    output: tl.tensor,
    count: int,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.load(indices + i, i < count, 0)
    value = tl.load(grad + i, i < count, 0.0)
    tl.store(output + i // K * WIDTH + col, value, i < count)


class _GatherCtx(FunctionCtx[Tensor]):
    width: int


class _GatherScores(Function):
    @staticmethod
    def forward(ctx: _GatherCtx, scores: Tensor, indices: Tensor) -> Tensor:
        ctx.save_for_backward(indices)
        ctx.width = scores.size(1)
        return scores.gather(1, indices)

    @staticmethod
    def backward(ctx: _GatherCtx, grad: Tensor) -> tuple[Tensor, None]:
        (indices,) = ctx.saved_tensors
        # Each expert is selected once at most, so a direct scatter is
        # deterministic and avoids sorting the contributions in backward.
        out = grad.new_zeros((grad.size(0), ctx.width))
        _scatter_scores[(triton.cdiv(grad.numel(), 256),)](
            grad.contiguous(), indices, out, grad.numel(), grad.size(1), ctx.width, 256
        )
        return out, None


def gather_scores(scores: Tensor, indices: Tensor) -> Tensor:
    """Gather distinct expert IDs or a permutation of the selected routes per row."""
    if not scores.is_cuda or not indices.numel():
        return scores.gather(1, indices)
    return _GatherScores.apply(scores, indices.contiguous())


def softmax_topk(logits: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Keep PyTorch's FP32 softmax and final small sort for exact score and tie order."""
    p = logits.softmax(dim=-1, dtype=torch.float32)
    if not p.is_cuda or p.ndim != 2 or not p.numel() or not 1 <= k <= 16:
        return p.topk(k)
    rows, experts = p.shape
    if experts not in (64, 128, 256, 512):
        return p.topk(k)
    ids = p.new_empty((rows, k), dtype=torch.int64)
    _router_topk[(rows,)](p, ids, experts, k, next_power_of_2(k), num_warps=1)
    order = p.detach().gather(1, ids).argsort(descending=True)
    ids = ids.gather(1, order)
    return gather_scores(p, ids), ids
