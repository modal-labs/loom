"""FA4 backward with a vectorized relative score and its bias gradient."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from flash_attn.cute.config import (
    BwdHeuristicInputs,
    Sm100BwdRegisters,
    select_bwd_config,
)
from flash_attn.cute.interface import _flash_attn_bwd
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch import Tensor

from ..fa4 import _offsets, _window_size


def _groups(tokens: int, count: int) -> int:
    # FA4 reads the entire 128x128 tile before masking. Its outermost
    # queries can exceed the document by 127 (32 four-query groups), and
    # lag can extend by 127+127 beyond the window. Two guard groups on
    # either side cover those 254 columns even for the smallest width, 128.
    return (tokens + 3 * count) // 4 + 32 + 2 + 2


def supports_relative_fa4_backward(
    q: Tensor, bank: Tensor, lengths: tuple[int, ...]
) -> bool:
    """Additional constraints for a window that already used FA4 forward."""
    rank, width = bank.shape
    # The row packer uses one grid Z per document and four rank-16 rows
    # per group. The callbacks use signed int32 indices into the bias.
    elements = _groups(q.size(1), len(lengths)) * q.size(2) * (width + 4) * 4
    return (
        rank == 16 and len(lengths) <= 65535 and min(lengths) > 0 and elements < 2**31
    )


# On SM100, FA4 exposes four adjacent queries per backward callback when
# using aux_scalars. An aux_tensor would force scalar loads and stores.
# Each column corresponds to one key, and every valid score has one writer.
@lru_cache
def _callbacks(width: int) -> tuple[Callable, Callable]:
    @cute.jit
    def _relative_scores(
        scores: cute.TensorSSA,
        b_idx: cute.TensorSSA,
        h_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info: SeqlenInfoQK,
        aux_tensors: tuple,
        aux_scalars: tuple,
    ) -> cute.TensorSSA:
        lag = q_idx[0] - kv_idx[0] + seqlen_info.seqlen_k - seqlen_info.seqlen_q + 3
        group = (seqlen_info.offset_q + 3 * b_idx[0] + q_idx[0] + 8) // 4
        idx = ((h_idx[0] * aux_scalars[2] + group) * (width + 4) + lag) * 4
        p = cute.make_ptr(
            cutlass.BFloat16,
            aux_scalars[0],
            cutlass.AddressSpace.gmem,
            assumed_align=16,
        )
        src = cute.make_tensor((p + idx).align(8), cute.make_layout((4,)))
        tmp = cute.make_rmem_tensor((4,), cutlass.BFloat16)
        cute.autovec_copy(src, tmp)
        return scores + tmp.load().to(cutlass.Float32)

    @cute.jit
    def _relative_scores_backward(
        grad: cute.TensorSSA,
        scores: cute.TensorSSA,
        b_idx: cute.TensorSSA,
        h_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info: SeqlenInfoQK,
        aux_tensors: tuple,
        aux_scalars: tuple,
    ) -> cute.TensorSSA:
        lag = q_idx[0] - kv_idx[0] + seqlen_info.seqlen_k - seqlen_info.seqlen_q + 3
        group = (seqlen_info.offset_q + 3 * b_idx[0] + q_idx[0] + 8) // 4
        idx = ((h_idx[0] * aux_scalars[2] + group) * (width + 4) + lag) * 4
        p = cute.make_ptr(
            cutlass.BFloat16,
            aux_scalars[1],
            cutlass.AddressSpace.gmem,
            assumed_align=16,
        )
        # Do not clamp stores. Invalid lanes would alias the final valid score.
        if (cutlass.Uint32(lag) < cutlass.Uint32(width + 3)) & (
            q_idx[0] < seqlen_info.seqlen_q
        ):
            dst = cute.make_tensor((p + idx).align(8), cute.make_layout((4,)))
            tmp = cute.make_rmem_tensor((4,), cutlass.BFloat16)
            tmp.store(grad.to(cutlass.BFloat16))
            cute.autovec_copy(tmp, dst)
        return grad

    return _relative_scores, _relative_scores_backward


@triton.jit
def _clear_missing_lags(
    DB: tl.tensor,
    CU: tl.tensor,
    CK: tl.tensor,
    G: tl.tensor,
    H: tl.constexpr,
    W: tl.constexpr,
) -> None:
    # Only the leading W queries of a document can lack distant keys.
    # A partial last group may also lack up to three queries.
    stride: tl.constexpr = 4 * (W + 4)
    idx = tl.program_id(0)
    doc = idx // ((W // 4) * H)
    k = idx // H % (W // 4)
    h = idx % H
    q0 = tl.load(CU + doc)
    qlen = tl.load(CU + doc + 1) - q0
    length = tl.load(CK + doc + 1) - tl.load(CK + doc)
    group = (q0 + doc * 3 + 8) // 4
    off = 4 * k + length - qlen
    if k == 0:
        tail = ((group + ((qlen - 1) // 4)) + G * h) * stride
        tl.store(DB + tail + tl.arange(0, 16), 0.0)
    if (4 * k < qlen) & (off < W - 1):
        row = DB + (group + k + G * h) * stride
        i = tl.arange(0, 512)
        for j in tl.static_range(0, W * 4, 512):
            z = i + j + 16
            tl.store(row + z, 0.0, z >= (off + 4) * 4)


@triton.jit
def _clear_padding(DB: tl.tensor, M: tl.tensor, W: tl.constexpr) -> None:
    # Zero the extra alignment column. Even a zero GEMM weight would
    # propagate a NaN read from uninitialized memory.
    stride: tl.constexpr = 4 * (W + 4)
    idx = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    i = idx // 4
    tl.store(DB + (i + 1) * stride - 4 + idx % 4, 0.0, i < M)


@triton.jit
def _relative_rows(
    R: tl.tensor,
    Grouped: tl.tensor,
    CU: tl.tensor,
    G: tl.tensor,
    H: tl.constexpr,
    BWD: tl.constexpr,
) -> None:
    doc = tl.program_id(2)
    h = tl.program_id(1)
    start = tl.load(CU + doc)
    end = tl.load(CU + doc + 1)
    group = (start + doc * 3 + 8) // 4
    first = tl.program_id(0) * 64
    if first < end - start:
        i = first * 16 + tl.arange(0, 1024)
        t = start + i // 16
        packed = Grouped + (h * G + group) * 64 + i
        rows = R + (t * H + h) * 16 + i % 16
        if BWD:
            tl.store(rows, tl.load(packed, t < end, 0.0), t < end)
        else:
            tl.store(packed, tl.load(rows, t < end, 0.0), t < end)


def relative_fa4_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rows: Tensor,
    bank: Tensor,
    out: Tensor,
    lse: Tensor,
    do: Tensor,
    dl: Tensor,
    pairs: tuple[tuple[int, int], ...],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Differentiate a packed local window with a frozen rank-16 lag table."""
    _, t, h, d = q.shape
    width = bank.size(1)
    lengths, kv_lengths = zip(*pairs, strict=True)
    g = _groups(t, len(lengths))
    cu = _offsets(lengths, q.device)
    ck = _offsets(kv_lengths, q.device)
    # A block-diagonal weight produces adjacent query lanes with the same
    # key at the same column. Head-major keeps a CTA's rows together.
    weight = bank.new_zeros((4, 16, width + 4, 4))
    for i in range(4):
        weight[i, :, 3 - i : width + 3 - i, i] = bank
    weight = weight.view(64, -1)
    grid = (triton.cdiv(max(lengths), 64), h, len(lengths))
    grouped = rows.new_zeros((h * g, 64))
    _relative_rows[grid](rows, grouped, cu, g, h, False, num_warps=2)
    bias = grouped @ weight
    db = torch.empty_like(bias)
    _clear_missing_lags[(len(lengths) * (width // 4) * h,)](db, cu, ck, g, h, width)
    _clear_padding[(triton.cdiv(db.size(0), 512),)](db, db.size(0), width)

    gpu = torch.cuda.get_device_properties(q.device)
    inputs = BwdHeuristicInputs(
        device_arch=gpu.major * 10 + gpu.minor,
        head_dim=d,
        head_dim_v=d,
        num_heads=h,
        num_heads_kv=k.size(2),
        dtype=str(q.dtype),
        has_cu_seqlens=True,
        local=True,
        deterministic=True,
        has_score_mod=True,
        has_score_mod_bwd=True,
        disable_2cta=True,
        requested_tile_n=128,
    )
    config = replace(
        select_bwd_config(inputs),
        registers=Sm100BwdRegisters(reduce=136, compute=152, load=72, mma=72, empty=24),
    )
    score_fn, score_grad = _callbacks(width)
    left, right = _window_size(width)
    dq, dk, dv = _flash_attn_bwd(
        q[0],
        k[0],
        v[0],
        out[0],
        do[0],
        lse[0].T.contiguous(),
        cu_seqlens_q=cu,
        cu_seqlens_k=ck,
        max_seqlen_q=max(lengths),
        max_seqlen_k=max(kv_lengths),
        causal=True,
        window_size_left=left,
        window_size_right=right,
        deterministic=True,
        score_mod=score_fn,
        score_mod_bwd=score_grad,
        aux_scalars=(
            cutlass.Int64(bias.data_ptr()),
            cutlass.Int64(db.data_ptr()),
            cutlass.Int32(g),
        ),
        dlse=dl[0].T.contiguous(),
        config=config,
    )[:3]
    dr = torch.empty_like(rows)
    _relative_rows[grid](dr, db @ weight.T, cu, g, h, True, num_warps=2)
    return dq[None], dk[None], dv[None], dr
