"""Adapter for Dist-MoE's fused peer-gather and NVFP4 W13 comparison kernel.

The comparison image supplies Dist-MoE at commit aebc6d1170c1e41203c6a4339504acb2f0cbbf97.
Its dense FPROP entry point returns the interleaved checkpoint channels in their
original order so Loom can apply the unmerged LoRA factors before the activation.
"""

from __future__ import annotations

from types import SimpleNamespace

import triton
import triton.language as tl
from torch import Tensor

from .blockscaled_moe import NativeNVFP4Weight
from .nvfp4_peer_gather import _record_stride
from .nvlink_moe import PeerPlan


@triton.jit
def _dispatch_table(
    Source: tl.tensor,
    Cu: tl.tensor,
    Peer: tl.tensor,
    Pointers: tl.tensor,
    RowIndex: tl.tensor,
    Splits: tl.tensor,
    E: tl.constexpr,
    EW: tl.constexpr,
    STEPS: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    experts = tl.arange(0, EW)
    starts = tl.load(Cu + experts, experts < E, 0)
    ends = tl.load(Cu + experts + 1, experts < E, 0)
    splits = tl.cdiv(ends - starts, 128) * 128
    padded_ends = tl.cumsum(splits, 0)
    if tl.program_id(0) == 0:
        tl.store(Splits + experts, splits, experts < E)
    row = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    # Each lane finds its expert in the vendor's 128-row-aligned input.
    lower = tl.full((WIDTH,), 0, tl.int32)
    upper = tl.full((WIDTH,), E, tl.int32)
    for _ in tl.static_range(STEPS):
        mid = (lower + upper) // 2
        end = tl.gather(padded_ends, tl.minimum(mid, E - 1), axis=0)
        right = (mid < E) & (end <= row)
        lower = tl.where(right, mid + 1, lower)
        upper = tl.where(right, upper, mid)
    expert = tl.minimum(lower, E - 1)
    start = tl.gather(starts, expert, axis=0)
    size = tl.gather(ends - starts, expert, axis=0)
    padded_start = tl.gather(padded_ends - splits, expert, axis=0)
    offset = row - padded_start
    real = (lower < E) & (offset < size)
    compact = start + offset
    src = tl.load(Source + compact, real, -1)
    base = tl.load(Peer + tl.maximum(0, src >> 32))
    token = (src & 0xFFFFFFFF) // TOPK
    tl.store(Pointers + row, tl.where(src >= 0, base + token * STRIDE, 0), row < CAP)
    tl.store(RowIndex + compact, tl.where(src >= 0, row, -1), real)


@triton.jit
def _aligned_table(
    Source: tl.tensor,
    Peer: tl.tensor,
    Dest: tl.tensor,
    Cu: tl.tensor,
    Splits: tl.tensor,
    ROWS: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    row = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    src = tl.load(Source + row, row < ROWS, -1)
    base = tl.load(Peer + tl.maximum(0, src >> 32))
    token = (src & 0xFFFFFFFF) // TOPK
    tl.store(Dest + row, tl.where(src >= 0, base + token * STRIDE, 0), row < ROWS)
    if tl.program_id(0) * WIDTH < E:
        start = tl.load(Cu + row, row < E, 0)
        end = tl.load(Cu + row + 1, row < E, 0)
        tl.store(Splits + row, end - start, row < E)


@triton.jit
def _compact_output(
    Padded: tl.tensor,
    Index: tl.tensor,
    Compact: tl.tensor,
    N: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    index = tl.load(Index + row)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    out = tl.load(Padded + index.to(tl.int64) * N + col, (index >= 0) & (col < N), 0)
    tl.store(Compact + row.to(tl.int64) * N + col, out, col < N)


def gather_gate_up_dist(
    x: Tensor,
    source: Tensor,
    cu: Tensor,
    bank: NativeNVFP4Weight,
    plan: PeerPlan,
    topk: int,
    *,
    assume_aligned: bool = False,
) -> Tensor:
    """Project published FourOverSix records using Dist-MoE's distributed GEMM.

    Call after publishing with `dist_layout=True` and fencing the peer group.
    Pass `assume_aligned` when the route planner already padded every expert to
    128 rows. That layout needs no output compaction. Null peer addresses cause
    the CuTe dispatch producer to zero the padded rows' FP4 codes and scales.
    """
    from dist_moe.kernels.blockscaled_config import NVFP4
    from dist_moe.kernels.dist_blockscaled_grouped_gemm import (
        dist_blockscaled_grouped_gemm_fprop_dispatch,
    )

    experts, n, k = bank.shape
    if k % 128 or n % 128:
        raise ValueError("Dist-MoE NVFP4 dispatch requires widths divisible by 128")
    if cu.shape != (experts + 1,) or bank.expert_scales is None:
        raise ValueError("expected an NVFP4 expert bank and its cumulative row counts")
    rows = source.numel()
    if rows == 0:
        return x.new_empty((0, n))
    splits = cu.new_empty(experts)
    if assume_aligned:
        if rows % 128:
            raise ValueError(
                "Dist-MoE aligned routing requires 128-row capacity alignment"
            )
        capacity = rows
        pointers = source.new_empty(capacity)
        _aligned_table[(triton.cdiv(max(capacity, experts), 256),)](
            source,
            plan.pointers,
            pointers,
            cu,
            splits,
            capacity,
            experts,
            topk,
            _record_stride(k),
            256,
        )
    else:
        # Sum of rounded splits is bounded by ceil(total/128) + experts - 1 tiles.
        capacity = (triton.cdiv(rows, 128) + experts - 1) * 128
        pointers = source.new_empty(capacity)
        index = cu.new_empty(rows)
        _dispatch_table[(triton.cdiv(capacity, 128),)](
            source,
            cu,
            plan.pointers,
            pointers,
            index,
            splits,
            experts,
            triton.next_power_of_2(experts),
            experts.bit_length(),
            topk,
            _record_stride(k),
            capacity,
            128,
        )
    w = bank.forward_operand
    output, _ = dist_blockscaled_grouped_gemm_fprop_dispatch(
        x=x,
        w=w.qdata.mT,
        sfb=w.scale.view(-1),
        split_sizes=splits,
        gather_ptrs=pointers,
        num_out_tokens=capacity,
        symm_mem_buffer=SimpleNamespace(hdl=plan.buffers[0][1]),
        format=NVFP4,
        blockscaled_dispatch=True,
        b_global_scale_inv=bank.expert_scales,
    )
    if assume_aligned:
        return output
    result = x.new_empty((rows, n))
    width = min(triton.next_power_of_2(n), 2048)
    _compact_output[(rows, triton.cdiv(n, width))](output, index, result, n, width)
    return result
