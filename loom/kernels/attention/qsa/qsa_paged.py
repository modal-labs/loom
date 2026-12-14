"""Compact four-token groups into paged FA4 tiles for sparse attention."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import triton
import triton.language as tl
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch import Tensor
from torch.nn import functional as F


@triton.jit
def _union(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return a | b


@triton.jit(do_not_specialize=["nq", "prefix", "stride", "words"])
def _page_table(
    flags: tl.tensor,
    table: tl.tensor,
    lengths: tl.tensor,
    nq: int,
    prefix: int,
    stride: int,
    words: int,
    BLOCK: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    rows = batch * 16 + tl.arange(0, 16)
    first = prefix + batch * 16
    count = 0
    for start in range(0, tl.cdiv(first + 16, 128), BLOCK):
        col = start + tl.arange(0, BLOCK)
        masks = tl.load(
            flags + rows[:, None] * stride + col[None, :],
            (rows[:, None] < nq) & (col[None, :] < stride),
            0,
        )
        union = tl.reduce(masks, 0, _union)
        page = start * 32 + tl.arange(0, BLOCK * 32)
        bits = tl.reshape(
            (union[:, None] >> tl.arange(0, 32)[None, :]) & 1, (BLOCK * 32,)
        )
        # Keep the entire diagonal so FA4's bottom-right causal mask still
        # lines up after compaction, even for an unaligned CP prefix.
        live = (((bits != 0) | (page >= first // 4)) & (page * 4 < first + 16)).to(
            tl.int32
        )
        offset = count + tl.cumsum(live, 0) - 1
        physical = tl.where(page * 4 < prefix + nq, page, 0)
        tl.store(table + batch * words * 32 + offset, physical, live != 0)
        count += tl.sum(live, 0)
    tl.store(lengths + batch, 4 * count - ((-prefix) & 3))


@triton.jit(do_not_specialize=["nq", "stride", "words"])
def _page_mask(
    flags: tl.tensor,
    table: tl.tensor,
    lengths: tl.tensor,
    compact: tl.tensor,
    nq: int,
    stride: int,
    words: int,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    batch = pid // 4
    rows = pid * 4 + tl.arange(0, 4)
    count = tl.cdiv(tl.load(lengths + batch), 4)
    for start in range(0, count, BLOCK):
        col = start + tl.arange(0, BLOCK)
        page = tl.load(table + batch * words * 32 + col, col < count, 0)
        mask = tl.load(
            flags + rows[:, None] * stride + page[None, :] // 32, rows[:, None] < nq, 0
        )
        kept = ((mask >> (page[None, :] & 31)) & 1) * (col[None, :] < count).to(
            tl.int32
        )
        bits = tl.sum(tl.reshape(kept << (col[None, :] & 31), (4, BLOCK // 32, 32)), 2)
        word = start // 32 + tl.arange(0, BLOCK // 32)
        tl.store(
            compact + rows[:, None] * words + word[None, :],
            bits,
            word[None, :] * 32 < count,
        )


def compact_pages(flags: Tensor, prefix: int) -> tuple[Tensor, Tensor, Tensor]:
    """Return sorted page IDs, token lengths and remapped per-query masks.

    A tile spans 16 queries sharing the union of their selected four-token
    pages. At 8 query heads per KV head this fills 128 MMA rows.
    """
    nq = flags.size(0)
    batches = (nq + 15) // 16
    words = (prefix + 16 * batches + 127) // 128
    table = flags.new_zeros(batches, words * 32)
    lengths = flags.new_empty(batches)
    compact = flags.new_zeros(batches * 16, words)
    _page_table[(batches,)](
        flags, table, lengths, nq, prefix, flags.stride(0), words, 256
    )
    _page_mask[(batches * 4,)](
        flags, table, lengths, compact, nq, flags.stride(0), words, 1024
    )
    return table, lengths, compact


@cute.jit
def _compact_mask(
    scores: cute.TensorSSA,
    b: cute.TensorSSA,
    h: cute.TensorSSA,
    q_idx: cute.TensorSSA,
    kv_idx: cute.TensorSSA,
    seqlen_info: SeqlenInfoQK,
    aux_tensors: list[cute.Tensor],
) -> cute.TensorSSA:
    row = b[0] * 16 + q_idx[0]
    page = kv_idx[0] >> 2
    word = aux_tensors[0][row, page >> 5] >> (page & 31)
    width = cutlass.const_expr(cute.size(scores.shape))
    bias = cute.make_rmem_tensor((width,), cutlass.Float32)
    for i in cutlass.range_constexpr(width):
        keep = (word >> (i // 4)) & 1
        bias[i] = -cutlass.Float32.inf if keep == 0 else cutlass.Float32(0.0)
    return scores + bias.load()


_compact_mask.__vec_size__ = 32


def _tiles(x: Tensor, size: int) -> Tensor:
    if pad := -x.size(0) % size:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
    return x.unflatten(0, (-1, size))


def paged_forward(
    q: Tensor, k: Tensor, v: Tensor, flags: Tensor
) -> tuple[Tensor, Tensor]:
    """Blackwell forward on one document or suffix, returning base-2 LSE."""
    n = q.size(0)
    table, lengths, compact = compact_pages(flags, k.size(0) - n)
    out, lse, *_ = _flash_attn_fwd(
        _tiles(q, 16),
        _tiles(k, 4),
        _tiles(v, 4),
        seqused_k=lengths,
        page_table=table,
        causal=True,
        pack_gqa=True,
        score_mod=_compact_mask,
        aux_tensors=[compact],
        return_lse=True,
    )
    assert lse is not None
    return out.flatten(0, 1)[:n], lse.transpose(1, 2).contiguous().view(-1, q.size(1))[
        :n
    ] * 1.4426950408889634
