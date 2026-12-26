"""Indexed attention shared by latent and separate key/value layouts."""

from __future__ import annotations

import torch
from torch import Tensor

from ...autograd import Function, FunctionCtx
from .backward import backward


def _aligned(x: Tensor) -> Tensor:
    # A contiguous view may start at a nonzero, unaligned storage offset.
    # The CuTe launch helper requires 16-byte alignment even for IDs.
    return (
        x.contiguous()
        if x.data_ptr() % 16 == 0
        else x.clone(memory_format=torch.contiguous_format)
    )


def sparse_attention(
    q: Tensor,
    kv: Tensor,
    ids: Tensor,
    sinks: Tensor | None,
    scale: float,
    *,
    unique: bool,
) -> Tensor:
    """All heads share ID rows. Each entry is -1 or an absolute KV index.

    Shared latents use their first 512 channels as values. Separate [K,V]
    rows use the second half as values. Repeated keys require unique=False.
    """
    t, h, d = q.shape
    if kv.ndim != 2 or not kv.size(0) or not (scale > 0):
        raise ValueError("Expected nonempty KV[S,D] and a positive scale")
    separate = kv.size(-1) == 2 * d
    if (separate and d != 256) or (
        not separate and (d not in (512, 576) or kv.size(-1) != d)
    ):
        raise ValueError("Expected 512/576-wide latents or separate 256-wide K and V")
    if ids.ndim != 2 or ids.size(0) != t or not ids.size(1) or not h:
        raise ValueError("Expected nonempty heads and IDs[T,K]")
    if q.dtype != torch.bfloat16 or kv.dtype != q.dtype or ids.dtype != torch.int32:
        raise ValueError("Expected BF16 Q/KV and int32 IDs")
    if sinks is not None and (sinks.shape != (h,) or sinks.dtype != torch.float32):
        raise ValueError("Expected FP32 sinks[H]")
    if not q.is_cuda or any(
        x is not None and x.device != q.device for x in (kv, ids, sinks)
    ):
        raise ValueError("Expected tensors on the same CUDA device")
    return _SparseAttention.apply(
        _aligned(q),
        _aligned(kv),
        _aligned(ids),
        _aligned(sinks) if sinks is not None else None,
        scale,
        unique,
    )


class _Context(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor, Tensor]):
    scale: float
    unique: bool
    sm100: bool


class _SparseAttention(Function):
    @staticmethod
    def forward(
        ctx: _Context,
        q: Tensor,
        kv: Tensor,
        ids: Tensor,
        sinks: Tensor | None,
        scale: float,
        unique: bool,
    ) -> Tensor:
        ctx.scale = scale
        ctx.unique = unique
        ctx.sm100 = torch.cuda.get_device_capability(q.device)[0] == 10
        # For separate K/V, a single 16-head Triton tile beats a mostly
        # empty 64-head MMA. Grouped backward still benefits from TMEM.
        small_mqa = kv.size(1) == 2 * q.size(-1) and q.size(1) <= 16
        if ctx.sm100 and not small_mqa:
            from . import sm100_forward

            if sinks is None:
                sinks = q.new_full((q.size(1),), -torch.inf, dtype=torch.float32)
            out, lse = sm100_forward.forward_lse(q, kv, ids, sinks, scale)
        else:
            from . import triton_forward

            out, lse = triton_forward.forward_lse(q, kv, ids, sinks, scale)
        ctx.save_for_backward(q, kv, ids, sinks, out, lse)
        return out

    @staticmethod
    def backward(
        ctx: _Context, dy: Tensor
    ) -> tuple[Tensor, Tensor, None, Tensor | None, None, None]:
        q, kv, ids, sinks, out, lse = ctx.saved_tensors
        if dy.data_ptr() % 16:
            dy = _aligned(dy)
        dq, dkv, dsink = backward(
            q,
            kv,
            ids,
            out,
            lse,
            dy,
            ctx.scale,
            unique=ctx.unique,
            use_tmem=ctx.sm100,
            grad_sink=ctx.needs_input_grad[3],
            sinks=sinks,
        )
        return dq, dkv, None, dsink, None, None
