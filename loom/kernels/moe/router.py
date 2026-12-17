"""Small top-k over expert probabilities with tie handling matching CUDA topk."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


@triton.jit
def _router_mm(
    X: tl.tensor,
    W: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_N: tl.constexpr,
    STRIDE_K: tl.constexpr,
    M_TILE: tl.constexpr,
    N_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
) -> None:
    m = tl.program_id(0) * M_TILE + tl.arange(0, M_TILE)
    n = tl.program_id(1) * N_TILE + tl.arange(0, N_TILE)
    acc = tl.full((M_TILE, N_TILE), 0, tl.float32)
    for block in range(tl.cdiv(K, K_TILE)):
        k = block * K_TILE + tl.arange(0, K_TILE)
        x = tl.load(
            X + m[:, None] * K + k[None, :],
            (m[:, None] < rows) & (k[None, :] < K),
            0.0,
        )
        w = tl.load(
            W + k[:, None] * STRIDE_K + n[None, :] * STRIDE_N,
            (k[:, None] < K) & (n[None, :] < N),
            0.0,
        )
        acc = tl.dot(x.to(tl.float32), w.to(tl.float32), acc, input_precision="ieee")
    tl.store(
        Y + m[:, None] * N + n[None, :], acc, (m[:, None] < rows) & (n[None, :] < N)
    )


def _project(x: Tensor, weight: Tensor, dtype: torch.dtype) -> Tensor:
    n, k = weight.shape
    rows = x.reshape(-1, k).contiguous()
    out = x.new_empty((*x.shape[:-1], n), dtype=dtype)
    m_tile, n_tile = 64, 64 if n >= 64 else 16
    grid = triton.cdiv(len(rows), m_tile), triton.cdiv(n, n_tile)
    _router_mm[grid](
        rows, weight, out, len(rows), n, k, *weight.stride(), m_tile, n_tile, 32
    )
    return out


class _RouterCtx(FunctionCtx[Tensor]):
    dtype: torch.dtype


class _FrozenProjection(Function):
    @staticmethod
    def forward(ctx: _RouterCtx, x: Tensor, weight: Tensor) -> Tensor:
        ctx.save_for_backward(weight)
        ctx.dtype = x.dtype
        return _project(x, weight, torch.float32)

    @staticmethod
    def backward(ctx: _RouterCtx, grad: Tensor) -> tuple[Tensor, None]:
        (weight,) = ctx.saved_tensors
        return _project(grad, weight.T, ctx.dtype), None


def router_projection(x: Tensor, weight: Tensor, *, batch_invariant: bool) -> Tensor:
    """Keep FP32 dot products in the same order across pack sizes and replays."""
    if batch_invariant and x.is_cuda and x.numel() and not weight.requires_grad:
        return _FrozenProjection.apply(x, weight)
    return F.linear(x.float(), weight.float())


@triton.jit
def _router_topk(
    values: tl.tensor,
    bias: tl.tensor,
    chosen: tl.tensor,
    indices: tl.tensor,
    EXPERTS: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    PAD_K: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    expert = tl.arange(0, WIDTH)
    p = tl.load(values + row * EXPERTS + expert, expert < EXPERTS, 0.0)
    if bias is not None:
        # Match ATen's FP32 sigmoid. Bias affects only the expert selection.
        p = tl.div_rn(1.0, 1.0 + libdevice.exp(-p))
        score = p + tl.load(bias + expert, expert < EXPERTS, 0.0)
        # The correction may make scores negative. Map to unsigned sort keys.
        bits = score.to(tl.uint32, bitcast=True)
        code = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
        code = tl.where(expert < EXPERTS, code, 0).to(tl.uint32)
    else:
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
    valid = (code >= cutoff) & (rank <= K) & (expert < EXPERTS)
    dest = row * K + rank - 1
    tl.store(indices + dest, expert, valid)
    if chosen is not None:
        tl.store(chosen + dest, p, valid)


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
    _router_topk[(rows,)](
        p, None, None, ids, experts, experts, k, next_power_of_2(k), num_warps=1
    )
    order = p.detach().gather(1, ids).argsort(descending=True)
    ids = ids.gather(1, order)
    return gather_scores(p, ids), ids


@triton.jit
def _sigmoid_router_dx(
    weight: tl.tensor,
    ids: tl.tensor,
    probs: tl.tensor,
    grad: tl.tensor,
    dx: tl.tensor,
    HIDDEN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(K):
        offset = row * K + i
        expert = tl.load(ids + offset)
        p = tl.load(probs + offset)
        dlogit = tl.load(grad + offset) * (1.0 - p) * p
        w = tl.load(weight + expert * HIDDEN + col, col < HIDDEN, 0.0)
        acc = tl.fma(dlogit, w.to(tl.float32), acc)
    tl.store(dx + row * HIDDEN + col, acc, col < HIDDEN)


class _SigmoidTopK(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor,
        k: int,
        cached: tuple[Tensor, Tensor] | None,
        batch_invariant: bool,
    ) -> tuple[Tensor, Tensor]:
        if cached is None:
            # Keep the FP32 projection. A BF16 tensor-core reduction can
            # change near ties even with FP32 output.
            logits = router_projection(x, weight, batch_invariant=batch_invariant)
            rows, experts = logits.shape
            probs = logits.new_empty((rows, k))
            ids = logits.new_empty((rows, k), dtype=torch.int64)
            _router_topk[(rows,)](
                logits,
                bias,
                probs,
                ids,
                experts,
                next_power_of_2(experts),
                k,
                next_power_of_2(k),
                num_warps=1 if experts <= 256 else 4,
            )
        else:
            # Autograd attaches the replay node to the returned tensor. Keep
            # the checkpoint cache detached, including on repeated backwards.
            probs, ids = cached[0].detach(), cached[1]
        ctx.save_for_backward(weight, probs, ids)
        ctx.mark_non_differentiable(ids)
        return probs, ids

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor, _ids: Tensor | None
    ) -> tuple[Tensor, None, None, None, None, None]:
        weight, probs, ids = ctx.saved_tensors
        # Sum only the nonzero contributions, in the dense GEMM's expert order.
        ids, order = ids.sort(1)
        rows, k = ids.shape
        hidden = weight.size(1)
        dx = weight.new_empty((rows, hidden))
        _sigmoid_router_dx[(rows, triton.cdiv(hidden, 512))](
            weight,
            ids,
            probs.gather(1, order),
            grad.gather(1, order),
            dx,
            hidden,
            k,
            512,
            num_warps=2,
        )
        return dx, None, None, None, None, None


def sigmoid_topk(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    k: int,
    cached: tuple[Tensor, Tensor] | None = None,
    *,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return selected sigmoid probabilities and IDs for a bias-corrected router."""
    if x.ndim != 2 or weight.ndim != 2 or bias.shape != (weight.size(0),):
        raise ValueError("Expected router input [T,H], weights [E,H] and bias [E]")
    if (
        x.is_cuda
        and x.numel()
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and not weight.requires_grad
        and bias.is_contiguous()
        and bias.dtype == torch.float32
        and 1 <= k <= 16
        and k <= weight.size(0) <= 1024
    ):
        return _SigmoidTopK.apply(x, weight, bias, k, cached, batch_invariant)
    scores = router_projection(x, weight, batch_invariant=batch_invariant).sigmoid()
    if cached is None:
        ids = (scores.detach() + bias.detach()).topk(k, sorted=False).indices
    else:
        ids = cached[1]
    return gather_scores(scores, ids), ids
