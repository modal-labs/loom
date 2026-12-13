"""Sparse attention over a shared key/value latent, with one sink per head."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..autograd import Function, FunctionCtx


def sparse_mla(
    q: Tensor, kv: Tensor, indices: Tensor, sinks: Tensor, scale: float
) -> Tensor:
    """Attend from [T,H,D] queries to [S,D] latents.

    Each int32 [T,K] row supplies the same key indices to every head. The
    caller must supply -1 for masked entries and keep every other index in
    [0,S). The FP32 sink logits contribute only to softmax normalization.
    """
    if pad := -indices.size(-1) % 128:
        indices = F.pad(indices, (0, pad), value=-1)
    return _SparseMLA.apply(q, kv, indices, sinks, scale)


class _SparseMLACtx(FunctionCtx):
    scale: float
    deterministic: bool


class _SparseMLA(Function):
    # cuDNN's high-level training API doesn't expose deterministic dKV.
    @staticmethod
    def forward(
        ctx: _SparseMLACtx,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        sinks: Tensor,
        scale: float,
    ) -> Tensor:
        from cudnn.deepseek_sparse_attention import sparse_attention_forward_wrapper

        result = sparse_attention_forward_wrapper(
            q, kv, indices, attn_sink=sinks, softmax_scale=scale
        )
        out = result["out"]
        ctx.save_for_backward(q, kv, indices, sinks, out, result["lse"])
        ctx.scale = scale
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        return out

    @staticmethod
    def backward(ctx: _SparseMLACtx, dout: Tensor) -> tuple[Tensor | None, ...]:
        from cudnn.deepseek_sparse_attention import sparse_attention_backward_wrapper

        q, kv, indices, sinks, out, lse = ctx.saved_tensors
        # Many queries select the same keys. On Blackwell, recording dKV
        # contributions avoids serializing those writers in cuDNN's chain.
        mode = "records"
        if ctx.deterministic and torch.cuda.get_device_capability(q.device)[0] == 9:
            mode = "shards"
        result = sparse_attention_backward_wrapper(
            q,
            kv,
            out,
            dout,
            lse,
            sinks,
            indices,
            softmax_scale=ctx.scale,
            deterministic=ctx.deterministic,
            deterministic_dkv_mode=mode,
        )
        return result["dq"], result["dkv"], None, result["d_sink"], None
