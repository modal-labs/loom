"""Small top-k over expert probabilities with tie handling matching CUDA topk."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

from ...autograd import Function, FunctionCtx
from ...triton_utils import next_power_of_2


class _RouterCtx(FunctionCtx[Tensor, Tensor | None]):
    dtype: torch.dtype


class _RouterProjection(Function):
    @staticmethod
    def forward(ctx: _RouterCtx, x: Tensor, weight: Tensor) -> Tensor:
        n, k = weight.shape
        rows = x.reshape(-1, k).contiguous()
        ctx.save_for_backward(weight, rows if ctx.needs_input_grad[1] else None)
        ctx.dtype = x.dtype
        # Fix the reduction order across packed lengths. Keep the scores in
        # FP32 through expert selection, including for BF16 tensor-core inputs.
        if x.dtype == weight.dtype == torch.bfloat16 and k % 8 == n % 8 == 0:
            from ...quack import gemm

            out = gemm(
                rows, weight.contiguous().T, out_dtype=torch.float32, tuned=False
            )
            return out.view(*x.shape[:-1], n)

        # FP32 cuBLAS can split K on small shapes. Use identical geometry
        # even on the final tile, with no downcast for FP32 operands.
        tile = 4096
        out = x.new_empty((len(rows) + (-len(rows) % tile), n), dtype=torch.float32)
        wt = weight.float().T
        for start in range(0, len(rows), tile):
            block = rows[start : start + tile]
            if len(block) < tile:
                block = F.pad(block, (0, 0, 0, tile - len(block)))
            torch.mm(block.float(), wt, out=out[start : start + tile])
        return out[: len(rows)].view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx: _RouterCtx, grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
        weight, rows = ctx.saved_tensors
        dx = (grad @ weight.float()).to(ctx.dtype) if ctx.needs_input_grad[0] else None
        dw = None
        if rows is not None:
            dw = (grad.reshape(-1, weight.size(0)).T @ rows.float()).to(weight.dtype)
        return dx, dw


def router_projection(x: Tensor, weight: Tensor) -> Tensor:
    """Keep FP32 dot products in the same order across pack sizes and replays."""
    if x.is_cuda and x.numel():
        return _RouterProjection.apply(x, weight)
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
    BIAS_ON_LOGITS: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    expert = tl.arange(0, WIDTH)
    p = tl.load(values + row * EXPERTS + expert, expert < EXPERTS, 0.0)
    if bias is not None:
        # Match ATen's FP32 sigmoid. Bias affects only the expert selection.
        logits = p
        p = tl.div_rn(1.0, 1.0 + libdevice.exp(-p))
        score = (logits if BIAS_ON_LOGITS else p) + tl.load(
            bias + expert, expert < EXPERTS, 0.0
        )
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
        bias_on_logits: bool,
    ) -> tuple[Tensor, Tensor]:
        if cached is None:
            # Match the uncached router on the first forward and reuse its
            # discrete choices for checkpoint recomputation.
            logits = router_projection(x, weight)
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
                bias_on_logits,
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


def biased_topk(
    scores: Tensor,
    bias: Tensor,
    k: int,
    observe: Callable[[Tensor, Tensor, Tensor], None] | None = None,
    *,
    logits: Tensor | None = None,
) -> Tensor:
    """Select by corrected score and optionally report the best rejected score."""
    keys = scores if logits is None else logits
    corrected = keys.detach() + bias.detach()
    ids = corrected.topk(k, sorted=False).indices
    if observe is not None:
        # Keep the exact same top-k order and tie breaking as an unobserved
        # forward. The best unselected score is the (k+1)st.
        cutoff = corrected.scatter_(-1, ids, -torch.inf).amax(-1, keepdim=True)
        del corrected
        observe(
            scores.detach().reshape(-1, scores.size(-1)),
            cutoff.reshape(-1, 1),
            ids.reshape(-1, k),
        )
    return ids


def sigmoid_topk(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    k: int,
    cached: tuple[Tensor, Tensor] | None = None,
    *,
    bias_on_logits: bool = False,
    observe: Callable[[Tensor, Tensor, Tensor], None] | None = None,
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
        and observe is None
        and bias.is_contiguous()
        and bias.dtype == torch.float32
        and 1 <= k <= 16
        and k <= weight.size(0) <= 1024
    ):
        return _SigmoidTopK.apply(x, weight, bias, k, cached, bias_on_logits)
    logits = router_projection(x, weight)
    scores = logits.sigmoid()
    if cached is None:
        ids = biased_topk(
            scores, bias, k, observe, logits=logits if bias_on_logits else None
        )
    else:
        ids = cached[1]
    return gather_scores(scores, ids), ids
