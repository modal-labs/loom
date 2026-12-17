"""Sink-aware FlashAttention-4 for dense and packed causal attention."""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, TypedDict

import torch
import triton
import triton.language as tl
from torch import Tensor

from loom.hardware import require_training_gpu

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2

if TYPE_CHECKING:
    from flash_attn.cute.config import BwdConfig

    from ...engine import PackedDocuments


def _window_size(sliding_window: int | None) -> tuple[int | None, int | None]:
    """FA4 counts previous positions. Loom's window includes the current token."""
    return (sliding_window - 1, 0) if sliding_window is not None else (None, None)


# Packed backward saves these offsets even if scoring populated the cache.
@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _offsets(lengths: tuple[int, ...], device: torch.device) -> Tensor:
    return torch.tensor(
        tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device=device
    )


def _grouped_backward_config(
    q: Tensor, k: Tensor, v: Tensor, sequences: int, local: bool, deterministic: bool
) -> BwdConfig | None:
    """Prefer one KV gradient writer per tile when there is enough parallelism."""
    from flash_attn.cute.config import BwdHeuristicInputs, select_bwd_config

    # The pinned FA4 accepts even a 128-head pack, but it failed a B300
    # repeatability check. Leave groups beyond the measured range to FA4.
    group = q.size(-2) // k.size(-2)
    if not deterministic or group > 16:
        return None
    # Ordered dQ reductions form one chain per sequence and packed head.
    # Let FA4 choose a smaller pack if full groups would leave SMs idle.
    gpu = torch.cuda.get_device_properties(q.device)
    if sequences * k.size(-2) < gpu.multi_processor_count:
        return None
    config = select_bwd_config(
        BwdHeuristicInputs(
            device_arch=gpu.major * 10 + gpu.minor,
            head_dim=q.size(-1),
            head_dim_v=v.size(-1),
            num_heads=q.size(-2),
            num_heads_kv=k.size(-2),
            dtype=str(q.dtype),
            causal=not local,
            local=local,
            deterministic=deterministic,
            has_cu_seqlens=True,
            requested_pack_gqa=group,
        )
    )
    # FA4 checks the architecture and whether the group divides the tile.
    return config if config.pack_factor == group else None


@triton.jit
def _vector_dots(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    vectors: tl.int64,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    vector = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, TILE)
    offsets = vector[:, None] * DIM + col[None, :]
    mask = (vector[:, None] < vectors) & (col[None, :] < DIM)
    x = tl.load(a + offsets, mask, 0.0).to(tl.float32)
    y = tl.load(b + offsets, mask, 0.0).to(tl.float32)
    tl.store(out + vector, tl.sum(x * y, 1), vector < vectors)


def _sink_gradient(sinks: Tensor, lse: Tensor, out: Tensor, dout: Tensor) -> Tensor:
    """Each row leaves exp(sink - LSE) of its probability mass on the sink."""
    dots = torch.empty(out.shape[:-1], dtype=torch.float32, device=out.device)
    dim, block = out.size(-1), 32
    with torch.cuda.device(out.device):
        _vector_dots[(triton.cdiv(dots.numel(), block),)](
            dout.contiguous(), out, dots, dots.numel(), dim, next_power_of_2(dim), block
        )
    mass = torch.exp(sinks.float() - lse.transpose(-1, -2))
    return -(mass * dots).flatten(0, -2).sum(0).to(sinks.dtype)


class _AttentionOptions(TypedDict):
    softmax_scale: float
    causal: bool
    deterministic: bool

    max_seqlen_q: int
    max_seqlen_k: int


class _PackedAttentionCtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]
):
    window: tuple[int | None, int | None]
    options: _AttentionOptions
    kv_cut: int | None


class _PackedAttention(Function):
    """Choose the backward schedule independently of the packed forward."""

    @staticmethod
    def forward(
        ctx: _PackedAttentionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sinks: Tensor | None,
        q_cu: Tensor,
        k_cu: Tensor,
        window: tuple[int | None, int | None],
        options: _AttentionOptions,
        kv_cut: int | None,
    ) -> Tensor:
        from flash_attn.cute import flash_attn_varlen_func

        out, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=q_cu,
            cu_seqlens_k=k_cu,
            disable_scheduler_metadata=True,
            learnable_sink=sinks,
            window_size=window,
            return_lse=True,
            **options,
        )
        ctx.save_for_backward(q, k, v, sinks, out, lse, q_cu, k_cu)
        ctx.window, ctx.options, ctx.kv_cut = window, options, kv_cut
        return out

    @staticmethod
    def backward(ctx: _PackedAttentionCtx, dout: Tensor) -> tuple[Tensor | None, ...]:
        from flash_attn.cute.interface import _flash_attn_bwd

        # O and LSE already include the sink. FA4 only needs the sink itself
        # to compute dSink, and requesting dSink disables GQA packing.
        q, k, v, sinks, out, lse, q_cu, k_cu = ctx.saved_tensors
        if ctx.kv_cut is not None:
            # For one document, each rank has exactly two mirrored Q ranges.
            # The dense scheduler avoids FA4's long deterministic dQ waits
            # on unequal KV prefixes. Write both gradients directly in place.
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            half = q.size(0) // 2
            for qr, kr in (
                (slice(None, half), slice(None, ctx.kv_cut)),
                (slice(half, None), slice(ctx.kv_cut, None)),
            ):
                _flash_attn_bwd(
                    q[None, qr],
                    k[None, kr],
                    v[None, kr],
                    out[None, qr],
                    dout[None, qr],
                    lse[None, :, qr].contiguous(),
                    softmax_scale=ctx.options["softmax_scale"],
                    causal=True,
                    deterministic=True,
                    dq=dq[None, qr],
                    dk=dk[None, kr],
                    dv=dv[None, kr],
                )
            return dq, dk, dv, None, None, None, None, None, None

        left, right = ctx.window
        dq, dk, dv = _flash_attn_bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_seqlens_q=q_cu,
            cu_seqlens_k=k_cu,
            window_size_left=left,
            window_size_right=right,
            config=_grouped_backward_config(
                q,
                k,
                v,
                q_cu.numel() - 1,
                left is not None,
                ctx.options["deterministic"],
            ),
            **ctx.options,
        )
        dsinks = None
        if sinks is not None and ctx.needs_input_grad[3]:
            dsinks = _sink_gradient(sinks, lse, out, dout)
        return dq, dk, dv, dsinks, None, None, None, None, None


def fa4_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scaling: float,
    sliding_window: int | None,
    sinks: Tensor | None,
    packed: PackedDocuments | None,
    *,
    query_key_lengths: tuple[tuple[int, int], ...] | None = None,
) -> Tensor:
    """Run the native BF16/FP16 kernel on [batch, sequence, heads, dim]."""
    family = require_training_gpu(q.device)
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("FA4 requires Q, K and V in the same FP16 or BF16 dtype")
    if sinks is not None and sinks.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("FA4 requires FP16, BF16 or FP32 attention sinks")
    d, dv = q.size(-1), v.size(-1)
    limit = 256 if family == "hopper" else 128
    if (
        d % 8
        or dv % 8
        or (max(d, dv) > limit and (d, dv) not in ((192, 128), (256, 256)))
    ):
        raise ValueError(f"Unsupported FA4 head dimensions {(d, dv)} on {family}")

    from flash_attn.cute import flash_attn_varlen_func

    # Single sequences, rectangular batches and CP prefixes all use the
    # same varlen kernel. Different launch bounds can change the saved LSE.
    batch, length = q.shape[:2]
    if packed is not None:
        q_cu = k_cu = packed.cu_seqlens
        max_q = max_k = max(packed.physical_lengths)
    else:
        pairs = query_key_lengths or ((length, k.size(1)),)
        q_lengths, k_lengths = zip(*pairs, strict=True)
        q_cu = _offsets(q_lengths * batch, q.device)
        k_cu = _offsets(k_lengths * batch, k.device)
        max_q, max_k = max(q_lengths), max(k_lengths)

    # On Blackwell avoid switching between short and persistent kernels.
    bound = 512 if family == "blackwell" else 0
    options = _AttentionOptions(
        softmax_scale=scaling,
        causal=True,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        max_seqlen_q=max(max_q, bound),
        max_seqlen_k=max(max_k, bound),
    )
    window = _window_size(sliding_window)
    q, k, v = (x.flatten(0, 1) for x in (q, k, v))
    # Kimi K2.6 MLA avoids deterministic dQ stalls by splitting the two zigzag ranges.
    kv_cut = None
    if (
        family == "blackwell"
        and (d, dv) == (192, 128)
        and q.size(-2) == k.size(-2)
        and options["deterministic"]
        and sinks is None
        and sliding_window is None
        and batch == 1
        and packed is None
        and query_key_lengths is not None
        and len(query_key_lengths) == 2
        and query_key_lengths[0][0] == query_key_lengths[1][0]
    ):
        kv_cut = query_key_lengths[0][1]

    # Hopper cannot pack query heads in backward. Let FA4 compute trainable
    # sink gradients there instead of launching a separate reduction.
    grouped = q.size(-2) > k.size(-2) and (
        family == "blackwell" or sinks is None or not sinks.requires_grad
    )
    if torch.is_grad_enabled() and (grouped or kv_cut is not None):
        out = _PackedAttention.apply(
            q, k, v, sinks, q_cu, k_cu, window, options, kv_cut
        )
    else:
        out, _ = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=q_cu,
            cu_seqlens_k=k_cu,
            disable_scheduler_metadata=True,
            window_size=window,
            learnable_sink=sinks,
            **options,
        )
    return out.unflatten(0, (batch, length))
