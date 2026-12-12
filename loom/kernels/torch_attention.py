"""Memory-bounded PyTorch fallback for causal GQA, windows and learned sinks."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

# Cap scores per tile at 16 MiB in FP32, or one query row if it exceeds the cap.
_SCORE_ELEMENTS = 4 * 1024 * 1024
_QUERY_TOKENS = 128


def _block(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor | None,
    *,
    scaling: float,
    sliding_window: int | None,
    query_offset: int,
) -> Tensor:
    batch, queries, heads, dim = q.shape
    keys, kv_heads = k.size(1), k.size(2)
    groups = heads // kv_heads
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    # Fold GQA into the query axis. Keys and values are used once per KV head.
    query = (
        q.transpose(1, 2).reshape(batch, kv_heads, groups * queries, dim).to(acc_dtype)
    )
    scores = (query @ k.transpose(1, 2).to(acc_dtype).mT * scaling).reshape(
        batch, heads, queries, keys
    )
    qpos = torch.arange(query_offset, query_offset + queries, device=q.device)[:, None]
    kpos = torch.arange(keys, device=q.device)
    visible = kpos <= qpos
    if sliding_window is not None:
        visible &= kpos > qpos - sliding_window
    scores = scores.masked_fill(~visible, -torch.inf)
    if sinks is not None:
        sink = sinks.to(acc_dtype).view(1, heads, 1, 1).expand(batch, heads, queries, 1)
        scores = torch.cat((scores, sink), dim=-1)
    probs = scores.softmax(-1)[..., :keys].reshape(
        batch, kv_heads, groups * queries, keys
    )
    out = probs @ v.transpose(1, 2).to(acc_dtype)
    return out.reshape(batch, heads, queries, v.size(-1)).transpose(1, 2).to(q.dtype)


def torch_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scaling: float,
    sliding_window: int | None,
    sinks: Tensor | None,
) -> Tensor:
    batch, seq, heads, _ = q.shape
    # PyTorch's plain causal flag aligns the mask at the top left. For a
    # suffix of a gathered KV prefix we need the bottom-right diagonal.
    offset = k.size(1) - seq
    if offset == 0 and sinks is None and sliding_window is None:
        params = (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        options = dict(is_causal=True, scale=scaling, enable_gqa=heads != k.size(2))
        if batch * heads * seq**2 <= _SCORE_ELEMENTS:
            return F.scaled_dot_product_attention(*params, **options).transpose(1, 2)
        if q.is_cuda:
            # For long inputs exclude SDPA's quadratic math backend. Respect
            # caller-selected fast backends, including an explicit cuDNN choice.
            fast = [
                backend
                for backend, enabled in (
                    (
                        SDPBackend.FLASH_ATTENTION,
                        torch.backends.cuda.flash_sdp_enabled(),
                    ),
                    (
                        SDPBackend.EFFICIENT_ATTENTION,
                        torch.backends.cuda.mem_efficient_sdp_enabled(),
                    ),
                    (
                        SDPBackend.CUDNN_ATTENTION,
                        torch.backends.cuda.cudnn_sdp_enabled(),
                    ),
                )
                if enabled
            ]
            if fast:
                with sdpa_kernel(fast):
                    try:
                        return F.scaled_dot_product_attention(
                            *params, **options
                        ).transpose(1, 2)
                    except RuntimeError as e:
                        if "No available kernel" not in str(
                            e
                        ) and "No viable backend" not in str(e):
                            raise

    # Slice the keys to the union of visible windows before any conversion to
    # the accumulation dtype. One checkpoint per query tile keeps its attention
    # probabilities out of the saved activations and recomputes only that tile.
    key_span = (
        k.size(1)
        if sliding_window is None
        else min(k.size(1), sliding_window + _QUERY_TOKENS - 1)
    )
    tile = min(_QUERY_TOKENS, max(1, _SCORE_ELEMENTS // (batch * heads * key_span)))
    replay = (
        seq > tile
        and torch.is_grad_enabled()
        and any(t is not None and t.requires_grad for t in (q, k, v, sinks))
    )
    outputs = []
    for start in range(0, seq, tile):
        stop = min(seq, start + tile)
        first_key = (
            max(0, offset + start + 1 - sliding_window)
            if sliding_window is not None
            else 0
        )
        compute = partial(
            _block,
            scaling=scaling,
            sliding_window=sliding_window,
            query_offset=offset + start - first_key,
        )
        args = (
            q[:, start:stop],
            k[:, first_key : offset + stop],
            v[:, first_key : offset + stop],
            sinks,
        )
        out = (
            checkpoint(compute, *args, use_reentrant=False, preserve_rng_state=False)
            if replay
            else compute(*args)
        )
        outputs.append(out)
    return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
