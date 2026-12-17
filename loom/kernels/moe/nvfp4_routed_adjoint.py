"""NVFP4 input gradients with a distinct stochastic transpose per document.

Compact nonempty (expert, document) runs on device. The working set of
MXFP8 transposes has a fixed size limit, regardless of document count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..triton_utils import next_power_of_2
from .mxfp8_training import _scale_index
from .nvfp4_weight_cast import _requantize_tile

if TYPE_CHECKING:
    from ..rounding_rng import RoutedRounding
    from .blockscaled import NativeNVFP4Weight

_WORKSPACE_BYTES = 1 << 30


@triton.jit
def _earlier(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return tl.minimum(a, b)


@triton.jit
def _runs(
    Cu: tl.tensor,
    Keys: tl.tensor,
    Count: tl.tensor,
    Runs: tl.tensor,
    States: tl.tensor,
    Limit: tl.constexpr,
    Blocks: tl.constexpr,
    GATE: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
) -> None:
    # As for the saved gate cast, each expert gets a spare block for its tail.
    block = tl.program_id(0)
    ex = tl.arange(0, EPAD)
    starts = tl.load(Cu + ex, ex < E, 0x7FFFFFFF)
    expert = tl.sum(((starts // M + ex <= block) & (ex < E)).to(tl.int32), 0) - 1
    lo, hi = tl.load(Cu + expert), tl.load(Cu + expert + 1)
    begin = lo + (block - lo // M - expert) * M
    r = tl.arange(0, M)
    row = begin + r
    seed = tl.load(Keys + 2 * row, row < hi, 0)
    prev = tl.load(Keys + 2 * row - 2, (row > lo) & (row < hi), 0)
    nxt = tl.load(Keys + 2 * row + 2, row + 1 < hi, 0)
    first = ((row == lo) | (prev != seed)) & (row < hi)
    n = tl.sum(first.to(tl.int32), 0)
    if n == 0:
        return
    last = (nxt != seed) | (row + 1 >= hi)
    stop = tl.minimum(begin + M, hi)
    # Only the last new run can cross this block. Resolve the rest with
    # one reverse scan. Blocks inside a long run exit before this point.
    if stop < hi:
        key = tl.load(Keys + 2 * (stop - 1))
        going = True
        while (stop < hi) & going:
            k = tl.load(Keys + 2 * (stop + r), stop + r < hi, 0)
            done = tl.min(tl.where((k != key) | (stop + r >= hi), r, M), 0)
            stop += done
            going = done == M
    end = tl.associative_scan(
        tl.where(last & (row < hi), row + 1, stop), 0, _earlier, reverse=True
    )
    # Only scratch slot assignment depends on CTA order. Each output row
    # belongs to one run and its draws come from the original global expert.
    base = tl.atomic_add(Count, n, sem="relaxed")
    group = base + tl.cumsum(first.to(tl.int32), 0) - 1
    first &= group < Limit  # The caller validates Count without synchronizing.
    dest = Runs + 4 * group
    orig = tl.load(Keys + row * 2 + 1, first, 0).to(tl.uint64) >> 42
    tl.store(States + 2 * group, seed, first)
    tl.store(States + 2 * group + 1, ((2 + GATE) << 62) + orig * Blocks, first)
    tl.store(dest, row, first)
    tl.store(dest + 1, end, first)
    tl.store(dest + 2, expert, first)
    tl.store(dest + 3, (lo // 128 + expert) * 128 - lo, first)


@gluon.jit
def _convert(
    Packed: gl.tensor,
    Scales: gl.tensor,
    Outer: gl.tensor,
    Out: gl.tensor,
    SF: gl.tensor,
    States: gl.tensor,
    N: gl.constexpr,
    K: gl.constexpr,
    BK: gl.constexpr,
    Runs: gl.tensor,
    Count: gl.tensor,
    Offset: gl.tensor,
    Capacity: gl.constexpr,
) -> None:
    # Launch enough CTAs for a few matrices. Empty slots in the graph
    # bucket then cost one empty grid instead of one grid per matrix.
    end = gl.minimum(gl.load(Count) - Offset, Capacity)
    for i in range(gl.program_id(2), end, gl.num_programs(2)):
        run = Offset + i
        source = gl.load(Runs + run * 4 + 2).to(gl.int64)
        # The reservation already includes the global expert's block offset.
        _requantize_tile(
            Packed,
            Scales,
            Outer,
            Out,
            SF,
            States + 2 * run,
            source,
            gl.cast(i, gl.int64),
            0,
            gl.program_id(1),
            gl.program_id(0),
            N,
            K,
            BK,
        )


@triton.jit
def _gemm(
    Grad: tl.tensor,
    Scale: tl.tensor,
    Packed: tl.tensor,
    Scales: tl.tensor,
    Count: tl.tensor,
    Runs: tl.tensor,
    Slots: tl.tensor,
    Out: tl.tensor,
    Offset: tl.tensor,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    group = tl.program_id(1)
    idx = group + Offset
    if idx >= tl.load(Count):
        return
    nb = tl.program_id(0)
    start = tl.load(Runs + 4 * idx)
    end = tl.load(Runs + 4 * idx + 1)
    shift = tl.load(Runs + 4 * idx + 3)
    col = nb * BN + tl.arange(0, BN)
    for first in range(start + tl.program_id(2) * BM, end, tl.num_programs(2) * BM):
        row = first + tl.arange(0, BM)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for kb in range(tl.cdiv(K, BK)):
            k = kb * BK + tl.arange(0, BK)
            block = kb * (BK // 32) + tl.arange(0, BK // 32)
            x = tl.load(
                Grad + row[:, None].to(tl.int64) * K + k[None, :],
                (row < end)[:, None] & (k < K)[None, :],
                0,
            )
            xs = tl.load(
                Scale
                + _scale_index((row + shift)[:, None], block[None, :], tl.cdiv(K, 128)),
                (row < end)[:, None] & (block < K // 32)[None, :],
                0,
            )
            q = tl.load(
                Packed + (group.to(tl.int64) * N + col[:, None]) * K + k[None, :],
                (col < N)[:, None] & (k < K)[None, :],
                0,
            )
            sf = tl.load(
                Scales
                + group.to(tl.int64) * tl.cdiv(N, 128) * tl.cdiv(K, 128) * 512
                + _scale_index(col[:, None], block[None, :], tl.cdiv(K, 128)),
                (col < N)[:, None] & (block < K // 32)[None, :],
                0,
            )
            acc = tl.dot_scaled(x, xs, "e4m3", q.T, sf, "e4m3", acc)
        dest = row
        if Slots is not None:
            dest = tl.load(Slots + row, row < end, -1)
        tl.store(
            Out + dest[:, None].to(tl.int64) * N + col[None, :],
            acc,
            ((row < end) & (dest >= 0))[:, None] & (col < N)[None, :],
        )


def routed_nvfp4_adjoint(
    grad: Tensor,
    scales: Tensor,
    cu: Tensor,
    bank: NativeNVFP4Weight,
    rng: RoutedRounding,
    *,
    gate: bool,
    slots: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Multiply routed MXFP8 dY by the per-document MXFP8 weight adjoint."""
    experts, k, n = bank.shape
    assert bank.expert_scales is not None
    rows = grad.size(0)
    keys = rng.route_keys
    if keys.size(0) != rows:
        raise ValueError("one rounding key is required per routed row")
    if out is None:
        out = grad.new_empty((rows, n), dtype=torch.bfloat16)
    if not rows:
        return out
    with torch.cuda.device(grad.device):
        bm, bn, bk = 128, 128, 128
        limit = min(rows, experts * rng.max_runs_per_expert)
        runs = torch.empty((limit, 4), device=grad.device, dtype=torch.int32)
        states = torch.empty((limit, 2), device=grad.device, dtype=torch.uint64)
        count = runs.new_zeros(())
        _runs[(rows // bm + experts,)](
            cu,
            keys,
            count,
            runs,
            states,
            limit,
            k * n // 16,
            gate,
            experts,
            next_power_of_2(experts),
            bm,
        )
        torch._assert_async(count <= limit, "invalid NVFP4 expert run bound")
        # One GiB of graph scratch shared across all workspace tiles. The
        # launch count depends only on the bank and graph bucket geometry.
        scale_bytes = triton.cdiv(n, 128) * triton.cdiv(k, 128) * 512
        cap = min(limit, 65535, max(1, _WORKSPACE_BYTES // (n * k + scale_bytes)))
        weight = torch.empty((cap, n, k), device=grad.device, dtype=torch.uint8)
        sf = torch.empty((cap, scale_bytes), device=grad.device, dtype=torch.uint8)
        width = min(256, next_power_of_2(n))
        col_tiles, reduction_tiles = triton.cdiv(n, width), k // 32
        groups = triton.cdiv(4096, col_tiles * reduction_tiles)
        for offset in range(0, limit, cap):
            active = min(limit - offset, cap)
            _convert[(col_tiles, reduction_tiles, min(active, groups))](
                bank.forward_operand.qdata.mT.view(torch.uint8),
                bank.forward_operand.scale,
                bank.expert_scales,
                weight,
                sf,
                states,
                k,
                n,
                width,
                runs,
                count,
                offset,
                active,
                num_warps=4,
            )
            row_tiles = min(8, triton.cdiv(rows, min(active, experts) * bm))
            _gemm[(triton.cdiv(n, bn), active, row_tiles)](
                grad.view(torch.uint8),
                scales.view(torch.uint8),
                weight,
                sf,
                count,
                runs,
                slots,
                out,
                offset,
                k,
                n,
                bm,
                bn,
                bk,
                num_stages=3,
            )
    return out
