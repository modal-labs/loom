from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from torch import Tensor

_KERNELS: dict[tuple[str, int, int], Callable] = {}


def fp8_forward(
    q: Tensor,
    k: Tensor,
    w: Tensor,
    *,
    k_scale: Tensor,
    cu_seqlens_k_scale_padded: Tensor,
    ratio: int,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    q_causal_offsets: Tensor,
) -> dict[str, Tensor]:
    """Launch cuDNN's MXFP8 scorer with FP32 head weights.

    indexer_forward_wrapper only takes BF16 weights with MXFP8, although its
    kernel widens them to FP32. The scores may have up to three trailing
    columns of -inf, which keep their rows aligned for TMA without a copy.
    """
    from cudnn.deepseek_sparse_attention.indexer_forward.indexer_fwd_sm100_mxfp8 import (
        IndexerForwardSm100Mxfp8,
    )
    from cudnn.deepseek_sparse_attention.utils.compiler import (
        compile_options,
        gpu_arch_flag,
    )
    from cudnn.deepseek_sparse_attention.utils.runtime import resolve_stream
    from cudnn.deepseek_sparse_attention.utils.sm100.mxfp8_scale_utils import (
        make_scale_cu_seqlens_padded,
        minimal_padded_token_capacity,
    )
    from cudnn.deepseek_sparse_attention.utils.tensor_conversion import to_cute_tensor
    from cutlass import Float32, Int32

    rows, heads, width = q.shape
    # Query scales multiply the head weights. The MMA gets ones, stored in
    # tiles of 128 query heads that never straddle two documents.
    tile = 128 // heads
    documents = cu_seqlens_q.numel() - 1
    ones = torch.full(
        (1, minimal_padded_token_capacity(rows, documents, tile) * heads, 4),
        127,
        dtype=torch.uint8,
        device=q.device,
    ).view(torch.float8_e8m0fnu)
    scores = torch.full(
        (rows, (max_seqlen_k + 3) // 4 * 4),
        -torch.inf,
        dtype=torch.float32,
        device=q.device,
    )
    args = (
        q,
        k,
        w,
        ones,
        k_scale,
        scores[:, :max_seqlen_k],
        None,
        Float32(1.0),
        Int32(max_seqlen_q),
        Int32(max_seqlen_k),
        cu_seqlens_q,
        cu_seqlens_k,
        make_scale_cu_seqlens_padded(cu_seqlens_q, tile),
        cu_seqlens_k_scale_padded,
        q_causal_offsets,
        resolve_stream(device=q.device),
    )
    key = gpu_arch_flag(q.device), heads, ratio
    if key not in _KERNELS:
        from cutlass import cute

        def sample(arg: Any) -> Any:
            return to_cute_tensor(arg) if isinstance(arg, Tensor) else arg

        _KERNELS[key] = cute.compile(
            IndexerForwardSm100Mxfp8(width, heads, ratio=ratio, is_varlen=True),
            *map(sample, args),
            options=compile_options(gpu_arch=key[0]),
        )
    _KERNELS[key](*args)
    return {"scores": scores}


def fp8_scorer(scale: Tensor, cu_seqlens_k: Tensor) -> Callable[..., dict[str, Tensor]]:
    from cudnn.deepseek_sparse_attention.utils.sm100.mxfp8_scale_utils import (
        make_scale_cu_seqlens_padded,
        minimal_padded_token_capacity,
        pack_k_scale_thd,
    )

    # E8M0 is the biased exponent that BF16 stores above its seven mantissa bits.
    exponent = (scale.view(torch.int16) >> 7).to(torch.uint8)
    groups = exponent[:, None, None].expand(-1, 1, 4).contiguous()
    padded = make_scale_cu_seqlens_padded(cu_seqlens_k, 128)
    capacity = minimal_padded_token_capacity(
        scale.numel(), cu_seqlens_k.numel() - 1, 128
    )
    packed = torch.empty(
        (1, capacity, 4), dtype=torch.float8_e8m0fnu, device=scale.device
    )
    pack_k_scale_thd(
        groups.view(torch.float8_e8m0fnu), cu_seqlens_k, padded, out=packed
    )
    return partial(fp8_forward, k_scale=packed, cu_seqlens_k_scale_padded=padded)
