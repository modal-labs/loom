"""Sparse attention over a shared key/value latent, with one sink per head."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from itertools import accumulate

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
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    sinks: Tensor,
    scale: float,
    *,
    query_lengths: tuple[int, ...] = (),
    kv_lengths: tuple[int, ...] = (),
) -> Tensor:
    """Attend from [T,H,D] queries to [S,D] latents.

    Each int32 [T,K] row supplies the same key indices to every head. The
    caller must supply -1 for masked entries and keep every other index in
    [0,S). The FP32 sink logits contribute only to softmax normalization.
    Supply query and KV lengths for contiguous documents with disjoint keys
    to preserve the order of dKV reductions when repacking.
    """
    if pad := -indices.size(-1) % 128:
        indices = F.pad(indices, (0, pad), value=-1)
    if (query_lengths or kv_lengths) and (
        len(query_lengths) != len(kv_lengths)
        or sum(query_lengths) != len(q)
        or sum(kv_lengths) != len(kv)
    ):
        raise ValueError("sparse attention lengths must cover all queries and keys")

    return _SparseMLA.apply(q, kv, indices, sinks, scale, query_lengths, kv_lengths)


def _workspace_ranges(
    query_lengths: tuple[int, ...], kv_lengths: tuple[int, ...]
) -> Iterator[tuple[slice, slice, tuple[int, ...]]]:
    if not query_lengths:
        yield slice(None), slice(None), ()
        return
    # Cap both padded query rows and 128-plane dKV workspace (~2.25 GiB
    # at D576). A document over the bound keeps its own shape and uses
    # cuDNN's compact records layout.
    limit = 8192
    sizes = tuple(
        max(n + (-n % 128), keys)
        for n, keys in zip(query_lengths, kv_lengths, strict=True)
    )
    q_start = k_start = first = used = 0
    for stop, size in enumerate(sizes, 1):
        used += size
        if stop < len(sizes) and used + sizes[stop] <= limit:
            continue
        lengths = query_lengths[first:stop]
        q_end = q_start + sum(lengths)
        k_end = k_start + sum(kv_lengths[first:stop])
        yield (
            slice(q_start, q_end),
            slice(k_start, k_end),
            lengths if used <= limit else (),
        )
        first, q_start, k_start, used = stop, q_end, k_end, 0


@lru_cache(maxsize=16)
def _aligned_queries(
    widths: tuple[int, ...], stream: torch.cuda.Stream
) -> tuple[int, Tensor | None]:
    # cuDNN's deterministic M64 backward selects 32, 64 or 128 dKV
    # planes from query count. Start every document at plane zero
    # and always reach the 128-plane regime, even for a short pack.
    padding = tuple(-w % 128 for w in widths)
    total = max(384, sum(widths) + sum(padding))
    if total == sum(widths):
        return total, None
    shifts = torch.tensor(tuple(accumulate(padding, initial=0))[:-1], device="cpu")
    counts = torch.tensor(widths, device="cpu")
    rows = torch.arange(sum(widths), device=stream.device)
    return total, rows + shifts.to(stream.device, non_blocking=True).repeat_interleave(
        counts.to(stream.device, non_blocking=True), output_size=rows.numel()
    )


class _SparseMLACtx(FunctionCtx):
    scale: float
    deterministic: bool
    query_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]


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
        query_lengths: tuple[int, ...],
        kv_lengths: tuple[int, ...],
    ) -> Tensor:
        from cudnn.deepseek_sparse_attention import sparse_attention_forward_wrapper

        result = sparse_attention_forward_wrapper(
            q, kv, indices, attn_sink=sinks, softmax_scale=scale
        )
        out = result["out"]
        ctx.save_for_backward(q, kv, indices, sinks, out, result["lse"])
        ctx.scale = scale
        ctx.query_lengths, ctx.kv_lengths = query_lengths, kv_lengths
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        return out

    @staticmethod
    def backward(ctx: _SparseMLACtx, dout: Tensor) -> tuple[Tensor | None, ...]:
        # Forward uses a single packed call. Bound only the much larger
        # deterministic dKV workspace, with cuts between disjoint KV ranges.
        saved = ctx.saved_tensors
        outputs = [
            _backward(ctx, saved, dout, q, k, lengths)
            for q, k, lengths in _workspace_ranges(ctx.query_lengths, ctx.kv_lengths)
        ]
        if len(outputs) == 1:
            dq, dkv, ds = outputs[0]
        else:
            queries, keys, sinks = zip(*outputs, strict=True)
            dq, dkv, ds = torch.cat(queries), torch.cat(keys), torch.stack(sinks).sum(0)
        return dq, dkv, None, ds, None, None, None


def _backward(
    ctx: _SparseMLACtx,
    saved: tuple[Tensor, ...],
    dout: Tensor,
    queries: slice,
    keys: slice,
    widths: tuple[int, ...],
) -> tuple[Tensor, Tensor, Tensor]:
    from cudnn.deepseek_sparse_attention import sparse_attention_backward_wrapper

    q, kv, indices, sinks, out, lse = saved
    q, kv, indices = q[queries], kv[keys], indices[queries]
    out, dout, lse = out[queries], dout[queries], lse[queries]
    if keys.start:
        indices = torch.where(indices >= 0, indices - keys.start, -1)
    # Many queries select the same keys. On Blackwell, recording dKV
    # contributions avoids serializing those writers in cuDNN's chain.
    mode = "records"
    if ctx.deterministic:
        sm = torch.cuda.get_device_capability(q.device)[0]
        if sm == 9:
            mode = "shards"
        elif sm == 10 and q.shape[1:] == (96, 576) and kv.size(0) > 16384:
            # cuDNN's H96 two-CTA kernel ignores "records" and allocates
            # private dKV planes (54 GiB at 256K). One masked 64-key tile
            # selects the generic records kernel without changing attention.
            indices = F.pad(indices, (0, 64), value=-1)
    restore = None
    if widths and ctx.deterministic:
        mode = "shards"
        if sm == 10 and q.size(1) in (96, 128):
            # Keep the same generic M64 kernel when another document
            # changes the maximum index count in a pack.
            indices = F.pad(indices, (0, 64), value=-1)
        total, restore = _aligned_queries(widths, torch.cuda.current_stream(q.device))
        if restore is not None:

            def pad(x: Tensor, value: int = 0) -> Tensor:
                assert restore is not None
                return x.new_full((total, *x.shape[1:]), value).index_copy_(
                    0, restore, x
                )

            q, out, dout, lse = pad(q), pad(out), pad(dout), pad(lse)
            indices = pad(indices, -1)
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
    dq = result["dq"]
    if restore is not None:
        dq = dq.index_select(0, restore)
    return dq, result["dkv"], result["d_sink"]
