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
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sequences: int,
    local: bool,
    deterministic: bool,
    batch_invariant: bool,
) -> BwdConfig | None:
    """Select a fixed dK/dV reduction or favor occupancy for ordinary packs."""
    from flash_attn.cute.config import BwdHeuristicInputs, select_bwd_config

    if not deterministic:
        return None
    group = q.size(-2) // k.size(-2)
    gpu = torch.cuda.get_device_properties(q.device)
    if batch_invariant:
        # FA4 changes both packing and head loops with sequence counts and
        # lengths. Keep a power of two dividing the group (e.g. 2 for 24/4).
        # Packs larger than 16 failed a B300 repeatability check.
        pack = next((n for n in (16, 8, 4, 2) if group % n == 0), 0)
    else:
        # Ordered dQ reductions form one chain per sequence and packed head.
        # Let FA4 choose a smaller pack if full groups would leave SMs idle.
        if group > 16 or sequences * k.size(-2) < gpu.multi_processor_count:
            return None
        pack = group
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
            requested_pack_gqa=pack,
            requested_head_loop=False if batch_invariant else None,
        )
    )
    # FA4 checks the architecture and whether the group divides the tile.
    return config if batch_invariant or config.pack_factor == group else None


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


class _VarlenOptions(_AttentionOptions):
    max_seqlen_q: int
    max_seqlen_k: int


class _GroupedQueryAttentionCtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
    ]
):
    window: tuple[int | None, int | None]
    options: _AttentionOptions
    longest: tuple[int | None, int | None]
    batch_invariant: bool


class _GroupedQueryAttention(Function):
    """Run backward from the saved softmax statistics so FA4 can pack query heads."""

    @staticmethod
    def forward(
        ctx: _GroupedQueryAttentionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sinks: Tensor | None,
        q_cu: Tensor | None,
        k_cu: Tensor | None,
        window: tuple[int | None, int | None],
        options: _AttentionOptions,
        longest: tuple[int | None, int | None],
        batch_invariant: bool,
    ) -> Tensor:
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

        if q_cu is None:
            out, lse = flash_attn_func(
                q,
                k,
                v,
                learnable_sink=sinks,
                window_size=window,
                return_lse=True,
                **options,
            )
        else:
            out, lse = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=q_cu,
                cu_seqlens_k=k_cu,
                max_seqlen_q=longest[0],
                max_seqlen_k=longest[1],
                disable_scheduler_metadata=batch_invariant,
                learnable_sink=sinks,
                window_size=window,
                return_lse=True,
                **options,
            )
        ctx.save_for_backward(q, k, v, sinks, out, lse, q_cu, k_cu)
        ctx.window, ctx.options, ctx.longest = window, options, longest
        ctx.batch_invariant = batch_invariant
        return out

    @staticmethod
    def backward(
        ctx: _GroupedQueryAttentionCtx, dout: Tensor
    ) -> tuple[Tensor | None, ...]:
        from flash_attn.cute.interface import _flash_attn_bwd

        # O and LSE already include the sink. FA4 only needs the sink itself
        # to compute dSink, and requesting dSink disables GQA packing.
        q, k, v, sinks, out, lse, q_cu, k_cu = ctx.saved_tensors
        left, right = ctx.window
        config = None
        if q_cu is not None:
            config = _grouped_backward_config(
                q,
                k,
                v,
                q_cu.numel() - 1,
                left is not None,
                ctx.options["deterministic"],
                ctx.batch_invariant,
            )
        dq, dk, dv = _flash_attn_bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_seqlens_q=q_cu,
            cu_seqlens_k=k_cu,
            max_seqlen_q=ctx.longest[0],
            max_seqlen_k=ctx.longest[1],
            window_size_left=left,
            window_size_right=right,
            config=config,
            **ctx.options,
        )
        dsinks = None
        if sinks is not None and ctx.needs_input_grad[3]:
            dsinks = _sink_gradient(sinks, lse, out, dout)
        return dq, dk, dv, dsinks, None, None, None, None, None, None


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
    batch_invariant: bool = False,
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

    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

    window = _window_size(sliding_window)
    common = _AttentionOptions(
        softmax_scale=scaling,
        causal=True,
        deterministic=batch_invariant or torch.are_deterministic_algorithms_enabled(),
    )
    # Hopper cannot pack query heads in backward. Let FA4 compute trainable
    # sink gradients there instead of launching a separate reduction.
    grouped_backward = (
        torch.is_grad_enabled()
        and q.size(-2) > k.size(-2)
        and (family == "blackwell" or sinks is None or not sinks.requires_grad)
    )
    if query_key_lengths is not None and (
        batch_invariant or len(query_key_lengths) > 1
    ):
        q_lengths, k_lengths = zip(*query_key_lengths, strict=True)
        q_cu, k_cu = _offsets(q_lengths, q.device), _offsets(k_lengths, q.device)
        max_q, max_k = max(q_lengths), max(k_lengths)
    elif packed is not None and (batch_invariant or len(packed.physical_lengths) > 1):
        q_cu = k_cu = packed.cu_seqlens
        max_q = max_k = max(packed.physical_lengths)
    else:
        if grouped_backward:
            return _GroupedQueryAttention.apply(
                q, k, v, sinks, None, None, window, common, (None, None), False
            )
        return flash_attn_func(
            q, k, v, window_size=window, learnable_sink=sinks, **common
        )[0]
    if family == "blackwell" and batch_invariant:
        # The short-sequence kernel rounds LSE differently at <=128 tokens.
        # Raise only the scheduling bound. Disable dynamic varlen scheduling
        # in both forward paths too, since it can change GQA packing when
        # the mean sequence length drops below the query tile size.
        max_q, max_k = max(max_q, 256), max(max_k, 256)
    if grouped_backward:
        return _GroupedQueryAttention.apply(
            q[0],
            k[0],
            v[0],
            sinks,
            q_cu,
            k_cu,
            window,
            common,
            (max_q, max_k),
            batch_invariant,
        ).unsqueeze(0)
    options = _VarlenOptions(**common, max_seqlen_q=max_q, max_seqlen_k=max_k)
    out, _ = flash_attn_varlen_func(
        q[0],
        k[0],
        v[0],
        cu_seqlens_q=q_cu,
        cu_seqlens_k=k_cu,
        disable_scheduler_metadata=batch_invariant,
        window_size=window,
        learnable_sink=sinks,
        **options,
    )
    return out.unsqueeze(0)
