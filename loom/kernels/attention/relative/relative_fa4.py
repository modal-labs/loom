"""Packed Blackwell FA4 forward with a low-rank relative bias."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import triton
import triton.language as tl
from flash_attn.cute import flash_attn_varlen_func
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch import Tensor

from ...triton_utils import next_power_of_2
from ..fa4 import _offsets, _window_size


@triton.jit
def _relative_key_stripes(
    Rows: tl.tensor,
    Table: tl.tensor,
    Positions: tl.tensor,
    Bias: tl.tensor,
    prefix: tl.tensor,
    H: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
) -> None:
    # Rotate the learned lag table into key order during projection. In the
    # first document CP may have discarded keys before the visible window.
    t = tl.program_id(0)
    h = tl.program_id(2) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    i = tl.arange(0, K)
    p = tl.minimum(tl.load(Positions + t), t + prefix)
    row = tl.load(
        Rows + (t * H + h[:, None]) * R + i[None, :],
        (h[:, None] < H) & (i[None, :] < R),
        0.0,
    )
    lag = (p - j) & (W - 1)
    weight = tl.load(Table + lag[None, :] * R + i[:, None], i[:, None] < R, 0.0)
    scores = tl.dot(row, weight)
    # Keep consecutive queries for the same head and 32 keys together,
    # matching the order in which FA4 consumes a score tile.
    stripe = ((t // 16).to(tl.int64) * H + h[:, None]) * (W // 32) + j[None, :] // 32
    index = (stripe * 16 + t % 16) * 32 + j[None, :] % 32
    tl.store(Bias + index, scores, h[:, None] < H)


@cute.jit
def _relative_score(
    scores: cute.TensorSSA,
    b_idx: cute.TensorSSA,
    h_idx: cute.TensorSSA,
    q_idx: cute.TensorSSA,
    kv_idx: cute.TensorSSA,
    seqlen_info: SeqlenInfoQK,
    aux_tensors: list[cute.Tensor],
) -> cute.TensorSSA:
    bias = aux_tensors[0]
    row = seqlen_info.offset_q + q_idx[0]
    key = kv_idx[0]
    stripe = (key >> 5) & (bias.shape[2] - 1)
    src = bias[row >> 4, h_idx[0], stripe, row & 15, None]
    ptr = (src.iterator + (key & 16)).align(16)
    values = cute.make_rmem_tensor((16,), cutlass.BFloat16)
    cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout((16,))), values)
    return scores + values.load().to(cutlass.Float32)


_relative_score.__vec_size__ = 16


def relative_fa4_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rows: Tensor,
    bank: Tensor,
    pos: Tensor,
    lengths: tuple[int, ...],
    batch_invariant: bool,
) -> tuple[Tensor, Tensor]:
    _, tokens, heads, _ = q.shape
    rank, width = bank.shape
    prefix = k.size(1) - tokens
    kv_lengths = (lengths[0] + prefix, *lengths[1:])
    bias = rows.new_empty((triton.cdiv(tokens, 16), heads, width // 32, 16, 32))
    m, n, warps = (32, 64, 1) if heads <= 32 else (64, 128, 2)
    _relative_key_stripes[(tokens, width // n, triton.cdiv(heads, m))](
        rows,
        bank.T.contiguous(),
        pos,
        bias,
        prefix,
        heads,
        width,
        rank,
        m,
        n,
        max(16, next_power_of_2(rank)),
        num_warps=warps,
    )
    # A single query tile rounds the FP32 log normalizer differently.
    # Raise the scheduling bound without changing the actual sequence.
    bound = 512 if batch_invariant else 0
    out, lse = flash_attn_varlen_func(
        q[0],
        k[0],
        v[0],
        cu_seqlens_q=_offsets(lengths, q.device),
        cu_seqlens_k=_offsets(kv_lengths, q.device),
        max_seqlen_q=max(bound, *lengths),
        max_seqlen_k=max(bound, *kv_lengths),
        disable_scheduler_metadata=batch_invariant,
        causal=True,
        window_size=_window_size(width),
        pack_gqa=False,
        num_splits=1,
        score_mod=_relative_score,
        aux_tensors=[bias],
        return_lse=True,
    )
    return out[None], lse.T.contiguous()[None]
