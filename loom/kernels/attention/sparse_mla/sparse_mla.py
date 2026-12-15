"""Sparse attention over a shared key/value latent, with one sink per head."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ...autograd import Function, FunctionCtx
from .latent_rope import latent_rope


def _project(
    x: Tensor, weight: Tensor, rotary: Tensor | None, *, inverse: bool = False
) -> Tensor:
    # Keep token-major layout on both sides of the batched GEMM. Writing
    # head-major output and transposing back would copy [T,H,512] twice.
    heads, width, out = weight.shape
    tail = x.size(-1) - width
    y = x.new_empty((x.size(0), heads, out + tail))
    torch.bmm(x[..., :width].transpose(0, 1), weight, out=y[..., :out].transpose(0, 1))
    if tail:
        extra = x[..., width:]
        if rotary is not None:
            extra = latent_rope(extra, rotary, inverse=inverse)
        y[..., out:].copy_(extra)
    return y


class _ProjectHeads(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor | None, Tensor | None],
        x: Tensor,
        weight: Tensor,
        rotary: Tensor | None,
    ) -> Tensor:
        ctx.save_for_backward(weight, x if weight.requires_grad else None, rotary)
        return _project(x, weight, rotary)

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor | None, Tensor | None], dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        weight, x, rotary = ctx.saved_tensors
        dw = None
        if x is not None:
            dw = torch.bmm(
                x[..., : weight.size(1)].permute(1, 2, 0),
                dy[..., : weight.size(2)].transpose(0, 1),
            )
        dx = (
            _project(dy, weight.mT, rotary, inverse=True)
            if ctx.needs_input_grad[0]
            else None
        )
        return dx, dw, None


def project_heads(x: Tensor, weight: Tensor, rotary: Tensor | None = None) -> Tensor:
    """Project [T,H,I+R] by [H,I,O] and optionally rotate the R extra channels."""
    return _ProjectHeads.apply(x, weight, rotary)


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
        # Many queries select the same keys. On Blackwell, pre-planning
        # conflict-free 2-parity planes eliminates cuDNN's per-wave setup grids.
        mode = "records"
        if ctx.deterministic:
            sm = torch.cuda.get_device_capability(q.device)[0]
            if (
                sm == 10
                and q.dtype == torch.bfloat16
                and q.size(1) == 64
                and q.size(2) in (512, 576)
                and q.is_contiguous()
                and kv.is_contiguous()
                and out.is_contiguous()
                and dout.is_contiguous()
                and lse.is_contiguous()
                and sinks.is_contiguous()
                and indices.is_contiguous()
            ):
                from .preplanned_bwd_sm100 import (
                    preplanned_sparse_attention_backward_sm100,
                )

                dq, dkv, d_sink = preplanned_sparse_attention_backward_sm100(
                    q, kv, out, dout, lse, sinks, indices, ctx.scale
                )
                return dq, dkv, None, d_sink, None
            if sm == 9:
                mode = "shards"
            elif sm == 10 and q.shape[1:] == (96, 576) and kv.size(0) > 16384:
                # cuDNN's H96 two-CTA kernel ignores "records" and allocates
                # private dKV planes (54 GiB at 256K). One masked 64-key tile
                # selects the generic records kernel without changing attention.
                indices = F.pad(indices, (0, 64), value=-1)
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
