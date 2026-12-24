from __future__ import annotations

import torch
import triton
import triton.language as tl
from quack.gemm_interface import gemm_add
from torch import Tensor
from torch.nn import functional as F
from triton.tools.tensor_descriptor import TensorDescriptor

from ..hardware import training_gpu_family
from .autograd import Function, FunctionCtx
from .grouped_linear import grouped_mm, grouped_weight_gradient
from .lora import weight_gradient
from .mxfp8_linear import frozen_mxfp8_dx, frozen_mxfp8_mm
from .quack import bf16_residual
from .triton_utils import next_power_of_2


@triton.jit
def _adapter_rows(
    Ends: tl.tensor, m: tl.tensor, BANKS: tl.constexpr, BM: tl.constexpr
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    tile = tl.program_id(0)
    bank = tl.full((), 0, tl.int32)
    for i in tl.static_range(BANKS - 1):
        last_tile = tl.load(Ends + i) // BM + i
        bank += (tile > last_tile).to(tl.int32)
    row0 = (tile - bank) * BM
    row = row0 + tl.arange(0, BM)
    if BANKS == 1:
        valid = row < m
    else:
        start = tl.load(Ends + bank - 1, bank > 0, 0)
        stop = tl.load(Ends + bank)
        valid = (row >= start) & (row < stop)
    return bank, row0, row, valid


@triton.jit
def _shrink(
    X: tl.tensor,
    A: tl.tensor,
    Low: tl.tensor,
    Ends: tl.tensor,
    m: tl.tensor,
    K: tl.constexpr,
    R: tl.constexpr,
    LANES: tl.constexpr,
    SHARDS: tl.constexpr,
    BANKS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    bank, _, row, valid = _adapter_rows(Ends, m, BANKS, BM)
    shard = tl.program_id(1)
    rank = tl.arange(0, LANES)
    if R > LANES:
        rank += tl.program_id(2) * LANES
    span: tl.constexpr = K // SHARDS
    acc = tl.zeros((BM, LANES), tl.float32)
    for k in range(0, span, BK):
        col = shard * span + k + tl.arange(0, BK)
        x = tl.load(X + row[:, None].to(tl.int64) * K + col[None, :], valid[:, None], 0)
        a = tl.load(
            A + (bank * R + rank[None, :]) * K + col[:, None], rank[None, :] < R, 0
        )
        acc = tl.dot(x, a, acc)
    at = (row[:, None] * SHARDS + shard) * R + rank[None, :]
    tl.store(Low + at, acc, valid[:, None] & (rank[None, :] < R))


@triton.jit
def _finish(
    Parts: tl.tensor,
    Low: tl.tensor,
    B: tl.tensor,
    Ends: tl.tensor,
    Out: tl.tensor,
    m: tl.tensor,
    N: tl.constexpr,
    R: tl.constexpr,
    LANES: tl.constexpr,
    SHARDS: tl.constexpr,
    BANKS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TMA: tl.constexpr,
) -> None:
    bank, row0, row, live = _adapter_rows(Ends, m, BANKS, BM)
    col0 = tl.program_id(1) * BN
    col = col0 + tl.arange(0, BN)
    valid = live[:, None] & (col[None, :] < N)
    at = row[:, None].to(tl.int64) * N + col[None, :]
    if Low is not None:
        rank = tl.arange(0, LANES)
        b = tl.load(
            B + (bank * N + col[None, :]) * R + rank[:, None],
            (rank[:, None] < R) & (col[None, :] < N),
            0,
        )
    # Adding -0.0 preserves the sign of either zero in the first shard.
    total = tl.full((BM, BN), -0.0, tl.float32)
    stages: tl.constexpr = 3 if TMA else (4 if LANES <= 128 else 1)
    for shard in tl.range(SHARDS, num_stages=stages):
        if TMA:
            part = Parts.load([shard, row0, col0]).reshape(BM, BN)
        else:
            ptr = Parts + shard * tl.cast(m, tl.int64) * N + at
            part = tl.load(ptr, valid, 0)
        if Low is not None:
            low = tl.load(
                Low + (row[:, None] * SHARDS + shard) * R + rank[None, :],
                live[:, None] & (rank[None, :] < R),
                0,
            )
            delta = tl.dot(low, b, out_dtype=tl.float32)
            part = tl.fma(delta, 1.0, part.to(tl.float32)).to(tl.bfloat16)
        if Out is None:
            tl.store(ptr, part, valid)
        else:
            total += part.to(tl.float32)
    if TMA and BANKS == 1:
        Out.store([row0, col0], total.to(tl.bfloat16))
    elif Out is not None:
        tl.store(Out + at, total, valid)


def _add_lora(parts: Tensor, low: Tensor, b: Tensor, ends: Tensor | None) -> Tensor:
    shards, m, n = parts.shape
    cu = None
    if ends is not None and len(b) > 1:
        if shards > 1:
            offsets = torch.arange(shards, device=ends.device, dtype=ends.dtype) * m
            ends = (offsets[:, None] + ends).flatten()
            b = b.repeat(shards, 1, 1)
        cu = F.pad(ends, (1, 0))
    rows = low.transpose(0, 1).reshape(shards * m, -1)
    bank = b.mT if cu is not None else b[0].T
    return gemm_add(rows, bank, parts.flatten(0, 1), cu_seqlens_m=cu, tuned=False).view(
        shards, m, n
    )


class _SamplerCtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
    reduce: bool


class SamplerLinear(Function):
    """Compute BF16 local products with a sharded A and replicated B.

    A consumer of unreduced [shards, rows, outputs] must broadcast its sum's
    gradient along the first dimension.
    """

    @staticmethod
    def forward(
        ctx: _SamplerCtx,
        x: Tensor,
        values: Tensor,
        scales: Tensor,
        a: Tensor | None,
        b: Tensor | None,
        ends: Tensor | None,
        shards: int,
        reduce: bool,
    ) -> Tensor:
        m, k = x.shape
        n = values.size(0)
        ctx.reduce = reduce
        low = None
        parts = frozen_mxfp8_mm(x, values, scales, shards).view(shards, m, n)
        if m and (a is not None or reduce and shards > 1):
            banks, rank = (1, 0) if a is None else a.shape[:2]
            lanes = max(16, next_power_of_2(rank)) if rank else 0
            blocks = triton.cdiv(m, 64) + banks - 1
            with torch.cuda.device(x.device):
                if a is not None:
                    low = x.new_empty((m, shards, rank))
                    tile = min(lanes, 128)
                    _shrink[(blocks, shards, triton.cdiv(rank, tile))](
                        x, a, low, ends, m, k, rank, tile, shards, banks, 64, 128
                    )
                out = x.new_empty((m, n)) if reduce and shards > 1 else None
                aligned = (
                    training_gpu_family(x.device) == "blackwell"
                    and n % 8 == 0
                    and parts.is_contiguous()
                    and parts.data_ptr() % 16 == 0
                )
                if (
                    aligned
                    and out is None
                    and low is not None
                    and b is not None
                    and m > 1
                    and rank % 8 == 0
                    and b.dtype == torch.bfloat16
                    and b.is_contiguous()
                    and b.data_ptr() % 16 == 0
                    and (banks == 1 or ends is not None and ends.dtype == torch.int32)
                ):
                    parts = _add_lora(parts, low, b, ends)
                else:
                    tma = aligned and out is not None and lanes <= 64
                    bn = 128 if tma and n >= 128 else 64
                    _finish[(blocks, triton.cdiv(n, bn))](
                        TensorDescriptor.from_tensor(parts, [1, 64, bn])
                        if tma
                        else parts,
                        low,
                        b,
                        ends,
                        TensorDescriptor.from_tensor(out, [64, bn])
                        if tma and banks == 1
                        else out,
                        m,
                        n,
                        rank,
                        lanes,
                        shards,
                        banks,
                        64,
                        bn,
                        tma,
                        num_warps=bn // 16,
                    )
        else:
            out = None
        ctx.save_for_backward(
            values,
            scales,
            x if ctx.needs_input_grad[3] else None,
            a,
            b,
            ends,
            low if ctx.needs_input_grad[4] else None,
        )
        if out is not None:
            return out
        return parts[0] if reduce else parts

    @staticmethod
    def backward(ctx: _SamplerCtx, dy: Tensor) -> tuple[Tensor | None, ...]:
        values, scales, x, a, b, ends, low = ctx.saved_tensors
        if not ctx.reduce:
            if dy.size(0) > 1 and dy.stride(0) != 0:
                raise ValueError(
                    "Unreduced sampler projections require a broadcast gradient"
                )
            dy = dy[0]
        dy = dy.contiguous()
        dx = frozen_mxfp8_dx(dy, values, scales) if ctx.needs_input_grad[0] else None
        da = db = None
        if a is not None and b is not None and dy.numel():

            def mm(rows: Tensor, bank: Tensor) -> Tensor:
                return rows @ bank[0] if ends is None else grouped_mm(rows, bank, ends)

            def dw(grad: Tensor, rows: Tensor) -> Tensor:
                if ends is None:
                    return weight_gradient(grad, rows)[None]
                return grouped_weight_gradient(grad, rows, ends)

            dl = mm(dy, b)
            if dx is not None:
                if (
                    dl.dtype == a.dtype == dx.dtype == torch.bfloat16
                    and dl.size(1) in (8, 16, 24, 32)
                    and a.is_contiguous()
                    and a.storage_offset() % 8 == 0
                    and len(dl) > 1
                ):
                    cu = (
                        F.pad(ends, (1, 0)) if ends is not None and len(a) > 1 else None
                    )
                    bank = a if cu is not None else a[0]
                    dx = bf16_residual(dl, bank, dx, cu_seqlens_m=cu, tuned=False)["D"]
                else:
                    dx += mm(dl, a)
            if x is not None:
                da = dw(dl, x)
            if low is not None:
                db = dw(dy, low.flatten(1))
                if low.size(1) > 1:
                    db = db.unflatten(-1, low.shape[1:]).sum(-2, dtype=torch.float32)
        return dx, None, None, da, db, None, None, None
