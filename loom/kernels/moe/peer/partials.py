from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from loom.layers.moe import PartialMix

from ...autograd import Function
from ...grouped_linear import grouped_mm, grouped_weight_gradient
from ...triton_utils import next_power_of_2
from ..weights.blockscaled import NativePeerWeight, _project
from .blockscaled_scatter import scatter_down
from .mxfp8_gather import gather_down_grad
from .native import NativePeerPlan, _PeerDownCtx, _replay_down_grad
from .nvlink import (
    _pull,
    _pull_weighted_dy,
    gather_dy,
    score_gradients,
    use_grouped_pulls,
)


@triton.jit
def _rank_sums(
    Rows: tl.tensor,
    Weights: tl.tensor,
    Ids: tl.tensor,
    Low: tl.tensor,
    LOCAL: tl.constexpr,
    GPUS: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    LANES: tl.constexpr,
    RANK: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    gpu = tl.arange(0, LANES)[:, None]
    rank = tl.arange(0, RANK)[None, :]
    low = tl.zeros([LANES, RANK], tl.float32)
    for k in tl.static_range(K):
        route = token * K + k
        x = tl.load(Rows + route * R + rank, rank < R, 0.0).to(tl.float32)
        mine = gpu == tl.load(Ids + route) // LOCAL
        low = tl.where(mine, tl.fma(tl.load(Weights + route), x, low), low)
    tl.store(Low + (token * GPUS + gpu) * R + rank, low, (gpu < GPUS) & (rank < R))


@triton.jit
def _rank_rows(
    delta: tl.tensor, LANES: tl.constexpr, TILE: tl.constexpr
) -> tuple[tl.tensor, ...]:
    parts = (delta,)
    for i in tl.static_range(tl.constexpr(LANES.bit_length() - 1)):
        halves = ()
        for j in tl.static_range(1 << i):
            block = tl.reshape(parts[j], (2, TILE * (LANES >> (i + 1))))
            halves += tl.split(tl.trans(block))
        parts = halves
    return parts


@triton.jit
def _merge(
    Base: tl.tensor,
    Low: tl.tensor,
    B: tl.tensor,
    Adapters: tl.tensor,
    Weights: tl.tensor,
    Ids: tl.tensor,
    Shared: tl.tensor,
    Out: tl.tensor,
    Saved: tl.tensor,
    scale: tl.float32,
    shared_stride: tl.int64,
    adapter_stride: tl.int64,
    LOCAL: tl.constexpr,
    GPUS: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    LANES: tl.constexpr,
    RANK: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rows = ()
    for k in tl.static_range(K):
        route = token * K + k
        base = tl.load(Base + route * H + col)
        if Saved is not None:
            tl.store(Saved + route * H + col, base)
        owner = (tl.load(Ids + route) // LOCAL).to(tl.int32)
        rows += ((owner, tl.load(Weights + route), base.to(tl.float32)),)
    if Low is not None:
        gpu = tl.arange(0, LANES)[:, None]
        if Adapters is not None:
            B += tl.load(Adapters + token * adapter_stride).to(tl.int64) * (H * R)
        acc = tl.zeros((LANES, TILE), tl.float32)
        for start in range(0, R, RANK):
            rank = start + tl.arange(0, RANK)
            low = tl.load(
                Low + (token * GPUS + gpu) * R + rank[None, :],
                (gpu < GPUS) & (rank[None, :] < R),
                0.0,
            )
            b = tl.load(B + col[None, :] * R + rank[:, None], rank[:, None] < R, 0.0)
            acc = tl.dot(low, b, acc)
        delta = acc.to(tl.bfloat16)
        parts = _rank_rows(delta, LANES, TILE)
    for g in tl.static_range(GPUS):
        routed = tl.zeros((TILE,), tl.float32)
        for k in tl.static_range(K):
            owner, weight, row = rows[k]
            routed = tl.where(owner == g, tl.fma(weight, row, routed), routed)
        if Low is not None:
            routed += parts[g].to(tl.float32)
        part = (scale * routed).to(tl.bfloat16)
        shared = tl.load(Shared + g * shared_stride.to(tl.int64) + token * H + col)
        part = (part.to(tl.float32) + shared.to(tl.float32)).to(tl.bfloat16)
        if g == 0:
            total = part.to(tl.float32)
        else:
            total += part.to(tl.float32)
    tl.store(Out + token * H + col, total)


def rank_sums(
    rows: Tensor, weights: Tensor, ids: Tensor, gpus: int, local: int
) -> Tensor:
    """Weight each GPU's [routes, rank] LoRA-A rows into BF16 [tokens, gpus, rank]."""
    tokens, topk = ids.shape
    rank = rows.size(1)
    low = rows.new_empty((tokens, gpus, rank))
    _rank_sums[(tokens,)](
        rows,
        weights,
        ids,
        low,
        local,
        gpus,
        topk,
        rank,
        next_power_of_2(gpus),
        next_power_of_2(rank),
        num_warps=4,
    )
    return low


def merge_partials(
    base: Tensor,
    weights: Tensor,
    ids: Tensor,
    mix: PartialMix,
    local: int,
    *,
    low: Tensor | None = None,
    down_b: Tensor | None = None,
    adapters: Tensor | None = None,
    saved: Tensor | None = None,
) -> Tensor:
    """Mix unweighted [tokens * k, hidden] expert outputs as PartialMix describes.

    A sampler GPU owns local consecutive experts. down_b stacks one
    [hidden, rank] matrix per adapter, and adapters selects one per token.
    """
    tokens, topk = ids.shape
    hidden = base.size(1)
    out = base.new_empty((tokens, hidden))
    tile = min(256, hidden & -hidden)
    rank = 0 if low is None else low.size(2)
    if hidden == 6144 and topk == 8 and mix.shared.size(0) == 8 and rank in (16, 32):
        tile = 512
        if saved is not None:
            saved.copy_(base)
            saved = None
    _merge[(tokens, hidden // tile)](
        base,
        low,
        down_b,
        adapters,
        weights,
        ids,
        mix.shared,
        out,
        saved,
        mix.scale,
        mix.shared.stride(0),
        adapters.stride(0) if adapters is not None else 0,
        local,
        mix.shared.size(0),
        topk,
        hidden,
        rank,
        max(16, next_power_of_2(mix.shared.size(0))),
        min(128, max(16, next_power_of_2(rank))),
        tile,
        num_warps=4,
    )
    return out


class _PartialDownCtx(_PeerDownCtx):
    scale: float
    shared_shape: torch.Size


class PartialDown(Function):
    @staticmethod
    def forward(
        ctx: _PartialDownCtx,
        act: Tensor,
        reduced: Tensor | None,
        down_b: Tensor | None,
        scores: Tensor,
        shared: Tensor,
        ids: Tensor,
        source: Tensor,
        dest: Tensor,
        slots: Tensor,
        cu: Tensor,
        adapters: Tensor | None,
        ends: Tensor | None,
        bank: NativePeerWeight,
        plan: NativePeerPlan,
        scale: float,
        activation: str,
    ) -> Tensor:
        table, owner = plan.slots.buffers()
        route, mix = plan.route, PartialMix(shared, scale)
        gpus = shared.size(0)
        local = plan.experts_per_rank * route.group.size() // gpus
        packed_activation = scatter_down(act, cu, bank, slots, table)
        route.publish_returns(reduced)
        rows = low = None
        if reduced is not None:
            rank = reduced.size(1)
            rows = reduced.new_empty((scores.numel(), rank))
            _pull[(len(rows), 1)](
                route.pointers, dest, rows, rank, 1, next_power_of_2(rank)
            )
            low = rank_sums(rows, scores, ids, gpus, local)
        base = owner[: scores.numel()]
        keep = ctx.needs_input_grad[3] and not plan.replay_down
        saved = torch.empty_like(base) if keep else None
        out = merge_partials(
            base,
            scores,
            ids,
            mix,
            local,
            low=low,
            down_b=down_b,
            adapters=adapters,
            saved=saved,
        )
        down_b_input = (
            None if low is None else (scale * low.float().sum(1)).to(base.dtype)
        )
        replay: tuple[Tensor | None, ...] = None, None, None
        if plan.replay_down:
            replay = (
                packed_activation
                if packed_activation is not None
                else (act, None, None)
            )
        ctx.save_for_backward(
            scores, source, cu, saved, rows, down_b_input, down_b, ends, *replay
        )
        ctx.load_bank, ctx.plan, ctx.activation = bank.for_backward(), plan, activation
        ctx.ordered, ctx.scale, ctx.shared_shape = False, scale, shared.shape
        return out

    @staticmethod
    def backward(ctx: _PartialDownCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        scores, source, cu, saved, rows, down_b_input, down_b, ends, *replay = (
            ctx.saved_tensors
        )
        plan, route = ctx.plan, ctx.plan.route
        topk, hidden = plan.topk, plan.hidden
        assert ctx.load_bank is not None
        bank = ctx.load_bank()
        assert isinstance(bank, NativePeerWeight)
        rounding = bank.activation_rounding(source.numel() * hidden)
        grad = grad.contiguous()
        weights = ctx.scale * scores
        dlow = None
        if down_b is not None:
            assert ends is not None
            dlow = grouped_mm(grad, down_b, ends)
        da = None
        if replay[0] is not None:
            operands = None, None, None, None, *replay
            dy, ds = _replay_down_grad(
                ctx, grad, weights, source, cu, bank, operands, dlow
            )
        else:
            route.stage(grad, weights, dlow)
            ds = score_gradients(grad, scores, saved, False)
            if use_grouped_pulls(route, source, topk, hidden):
                dy = grad.new_empty((source.numel(), hidden))
                gather_dy(route, source, topk, dy)
            else:
                da, dy = gather_down_grad(
                    source, cu, bank, route, topk, rounding=rounding
                )
        if da is None:
            da = _project(dy, cu, bank.materialize_adjoint(cu=cu), rounding=rounding)
        dreduced = db = None
        if dlow is not None:
            assert down_b_input is not None and ends is not None
            rank = dlow.size(1)
            dreduced = grad.new_empty((source.numel(), rank))
            if dreduced.numel():
                _pull_weighted_dy[(source.numel(),)](
                    route.pointers + 2 * route.max_rows * hidden,
                    route.weight_pointers,
                    source,
                    dreduced,
                    rank,
                    topk,
                    next_power_of_2(rank),
                    None,
                    0,
                    1,
                    None,
                    None,
                    False,
                )
            if ds is not None:
                low_ds = score_gradients(dlow, scores, rows, False)
                assert low_ds is not None
                ds = ds + low_ds
            if ctx.needs_input_grad[2]:
                db = grouped_weight_gradient(grad, down_b_input, ends)
        ds = ctx.scale * ds if ds is not None else None
        dshared = grad.expand(ctx.shared_shape)
        return (da, dreduced, db, ds, dshared) + (None,) * 11
