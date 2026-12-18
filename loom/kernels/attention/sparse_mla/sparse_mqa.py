"""Sparse multi-query attention with separate key and value channels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...autograd import Function, FunctionCtx


@triton.jit
def _forward(
    Q: tl.tensor,
    KV: tl.tensor,
    Indices: tl.tensor,
    Out: tl.tensor,
    LSE: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    # One CTA owns all heads of a token. Read each selected KV row once
    # and consume it in the same position order for every document layout.
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    offsets = (row * H + h)[:, None] * D + d[None, :]
    q = tl.load(Q + offsets)
    peak = tl.full((H,), -float("inf"), tl.float32)
    denom = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, D), tl.float32)
    for start in range(0, K, BLOCK):
        ids = tl.load(Indices + row * K + start + tl.arange(0, BLOCK))
        ptr = KV + ids[:, None].to(tl.int64) * (2 * D) + d[None, :]
        k = tl.load(ptr, ids[:, None] >= 0, 0)
        v = tl.load(ptr + D, ids[:, None] >= 0, 0)
        logits = tl.dot(q, tl.trans(k)) * (D**-0.5 * 1.4426950408889634)
        logits = tl.where(ids[None, :] >= 0, logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        alpha = tl.exp2(peak - new_peak)
        p = tl.exp2(logits - new_peak[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
        peak = new_peak
    tl.store(Out + offsets, acc / denom[:, None])
    tl.store(LSE + row * H + h, (peak + tl.log2(denom)) * 0.6931471805599453)


class _SparseMQA(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, q: Tensor, kv: Tensor, indices: Tensor) -> Tensor:
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32)
        _forward[(q.size(0),)](
            q,
            kv,
            indices,
            out,
            lse,
            q.size(1),
            q.size(2),
            indices.size(1),
            64,
            num_stages=2,
            enable_fp_fusion=True,
        )
        ctx.save_for_backward(q, kv, indices, out, lse)
        return out

    @staticmethod
    def backward(ctx: FunctionCtx, dout: Tensor) -> tuple[Tensor, Tensor, None]:
        from cudnn.deepseek_sparse_attention import sparse_attention_backward_wrapper

        q, kv, indices, out, lse = ctx.saved_tensors
        # Treat [K,V] as one 512-wide latent. [Q,0] scores K and [0,dO]
        # differentiates V. Only O dot dO is needed, so its unused half can
        # be reconstructed as zero too. Save none of the padding in forward.
        width = q.size(-1)
        result = sparse_attention_backward_wrapper(
            F.pad(q, (0, width)),
            kv,
            F.pad(out, (width, 0)),
            F.pad(dout, (width, 0)),
            lse,
            q.new_full((q.size(1),), -torch.inf, dtype=torch.float32),
            indices,
            softmax_scale=width**-0.5,
            deterministic=True,
            deterministic_dkv_mode="records",
        )
        return result["dq"][..., :width], result["dkv"], None


def sparse_mqa(q: Tensor, kv: Tensor, indices: Tensor) -> Tensor:
    """[T,H,D] queries, [S,2D] keys and values, and [T,K] absolute row IDs.

    Each row selects at least one key. Unused slots at the end contain -1.
    """
    if not q.is_cuda:
        # Keep the reference reduction independent of padding in other rows.
        outputs = []
        for query, ids in zip(q, indices, strict=True):
            k, v = kv[ids[ids >= 0]].float().chunk(2, dim=-1)
            scores = (query.float() @ k.T) * q.size(-1) ** -0.5
            outputs.append(scores.softmax(-1) @ v)
        return torch.stack(outputs).to(q.dtype)
    if (
        q.dtype != torch.bfloat16
        or q.size(1) not in (16, 32)
        or q.size(2) != 256
        or kv.size(1) != 512
    ):
        raise ValueError("Sparse MQA expects 16 or 32 BF16 query heads of width 256")
    if pad := -indices.size(-1) % 128:
        indices = F.pad(indices, (0, pad), value=-1)
    return _SparseMQA.apply(q.contiguous(), kv.contiguous(), indices.contiguous())
