"""Sink-aware FlashAttention-4 for dense and packed causal attention."""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, TypedDict

import torch
from torch import Tensor

from loom.hardware import require_training_gpu

from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from flash_attn.cute.config import BwdConfig

    from ...engine import PackedDocuments


def fa4_attention_forward(
    module: torch.nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    *,
    scaling: float,
    s_aux: Tensor | None = None,
    sliding_window: int | None = None,
    dropout: float = 0.0,
    loom_packed_documents: PackedDocuments | None = None,
    **kwargs: object,
) -> tuple[Tensor, None]:
    if attention_mask is not None or dropout:
        raise ValueError(
            "Loom FA4 requires independent causal rows with zero attention dropout"
        )
    if not module.is_causal or query.size(-2) != key.size(-2):
        raise ValueError(
            "Loom FA4 expects equally long, causal training queries and keys"
        )
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    return fa4_attention(
        q, k, v, scaling, sliding_window, s_aux, loom_packed_documents
    ), None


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


class _AttentionOptions(TypedDict):
    softmax_scale: float
    causal: bool
    deterministic: bool


class _VarlenOptions(_AttentionOptions):
    max_seqlen_q: int
    max_seqlen_k: int


class _GroupedQueryAttentionCtx(FunctionCtx):
    window: tuple[int | None, int | None]
    options: _VarlenOptions


class _GroupedQueryAttention(Function):
    """Use the saved softmax statistics for backward, including any frozen sink."""

    @staticmethod
    def forward(
        ctx: _GroupedQueryAttentionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sinks: Tensor | None,
        q_cu: Tensor,
        k_cu: Tensor,
        window: tuple[int | None, int | None],
        options: _VarlenOptions,
    ) -> Tensor:
        from flash_attn.cute import flash_attn_varlen_func

        out, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=q_cu,
            cu_seqlens_k=k_cu,
            learnable_sink=sinks,
            window_size=window,
            return_lse=True,
            **options,
        )
        ctx.save_for_backward(q, k, v, out, lse, q_cu, k_cu)
        ctx.window, ctx.options = window, options
        return out

    @staticmethod
    def backward(
        ctx: _GroupedQueryAttentionCtx, dout: Tensor
    ) -> tuple[Tensor | None, ...]:
        from flash_attn.cute.interface import _flash_attn_bwd

        # O and LSE already include the sink. FA4 only needs the sink itself
        # to compute dSink, and requesting dSink disables GQA packing.
        q, k, v, out, lse, q_cu, k_cu = ctx.saved_tensors
        left, right = ctx.window
        config = _grouped_backward_config(
            q, k, v, q_cu.numel() - 1, left is not None, ctx.options["deterministic"]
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
            window_size_left=left,
            window_size_right=right,
            config=config,
            **ctx.options,
        )
        return dq, dk, dv, None, None, None, None, None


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

    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

    # FA4 counts previous positions; Loom's window includes the current token.
    window = (sliding_window - 1, 0) if sliding_window is not None else (None, None)
    common = _AttentionOptions(
        softmax_scale=scaling,
        causal=True,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if query_key_lengths is not None and len(query_key_lengths) > 1:
        q_lengths, k_lengths = zip(*query_key_lengths, strict=True)
        q_cu, k_cu = _offsets(q_lengths, q.device), _offsets(k_lengths, q.device)
        max_q, max_k = max(q_lengths), max(k_lengths)
    elif packed is not None and len(packed.physical_lengths) > 1:
        q_cu = k_cu = packed.cu_seqlens
        max_q = max_k = max(packed.physical_lengths)
    else:
        return flash_attn_func(
            q, k, v, window_size=window, learnable_sink=sinks, **common
        )[0]
    options = _VarlenOptions(**common, max_seqlen_q=max_q, max_seqlen_k=max_k)
    if (
        torch.is_grad_enabled()
        and q.size(-2) > k.size(-2)
        and (sinks is None or not sinks.requires_grad)
    ):
        return _GroupedQueryAttention.apply(
            q[0], k[0], v[0], sinks, q_cu, k_cu, window, options
        ).unsqueeze(0)
    out, _ = flash_attn_varlen_func(
        q[0],
        k[0],
        v[0],
        cu_seqlens_q=q_cu,
        cu_seqlens_k=k_cu,
        window_size=window,
        learnable_sink=sinks,
        **options,
    )
    return out.unsqueeze(0)


def register_fa4() -> str:
    try:
        from flash_attn.cute import flash_attn_func  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Install flash-attn-4 for the CUDA version used by PyTorch to select --attention fa4"
        ) from error
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    name = "loom_fa4"
    AttentionInterface.register(name, fa4_attention_forward)
    AttentionMaskInterface.register(name, flash_attention_mask)
    return name
