"""BF16 expert-parallel training with direct GEMM stores to source-owned route slots."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from .autograd import Function, FunctionCtx
from .cute_moe import _config, _project
from .nvlink_moe import (
    PeerPlan,
    _device_routes,
    _dots,
    _pull,
    _pull_sum,
    _pull_weighted_dy,
    prepare_peer_plan,
)
from .peer_slots import PeerSlots
from .scatter_gemm import scatter_project
from .triton_utils import next_power_of_2


@triton.jit
def _consume(
    Y: tl.tensor,
    Scores: tl.tensor,
    Out: tl.tensor,
    Snapshot: tl.tensor,
    K: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    WEIGHT: tl.constexpr,
    SAVE: tl.constexpr,
) -> None:
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, next_power_of_2(K))
    offset = (t * K + k[:, None]) * H + h[None, :]
    valid = (k[:, None] < K) & (h[None, :] < H)
    y = tl.load(Y + offset, valid, 0)
    if SAVE:
        tl.store(Snapshot + offset, y, valid)
    values = y.to(tl.float32)
    if WEIGHT:
        values *= tl.load(Scores + t * K + k, k < K, 0)[:, None]
    tl.store(Out + t * H + h, tl.sum(values, 0), h < H)


@dataclass
class ScatterPlan:
    group: dist.ProcessGroup
    route: PeerPlan | None
    slots: PeerSlots
    tokens: int
    topk: int
    hidden: int
    experts_per_rank: int

    def close(self) -> None:
        """Collectively release the plan after every backward and graph replay."""
        self.slots.close()
        self.route = None


def prepare_scatter_moe(
    group: dist.ProcessGroup,
    device: torch.device | str | int,
    *,
    tokens: int,
    topk: int,
    hidden: int,
    experts_per_rank: int,
    capacity: int,
) -> ScatterPlan:
    """Prepare fixed geometry on every rank of a peer-addressable Blackwell fabric.

    Capacity bounds the total incoming rows per rank across all its experts.
    A uniform upper bound for arbitrary routing is world_size * tokens * topk.
    Smaller bounds save memory; the on-device route planner checks all ranks'
    actual counts on every invocation, including CUDA graph replay.
    """
    if (
        group is None
        or min(tokens, topk, hidden, experts_per_rank) < 1
        or capacity < tokens * topk
        or hidden % 8
    ):
        raise ValueError(
            "expected an EP group, positive geometry, hidden width divisible by eight "
            "and capacity >= tokens * topk"
        )
    plan = prepare_peer_plan(
        group,
        device,
        max_rows=capacity,
        max_width=hidden,
        max_slots=tokens * topk,
        graphable=True,
    )
    table = PeerSlots(group, device, tokens * topk, hidden)
    if not capacity <= table.stride * group.size() < 2**31 - 1:
        table.close()
        raise ValueError(
            "scatter GEMM needs at least capacity slots and signed 32-bit addressing"
        )
    return ScatterPlan(group, plan, table, tokens, topk, hidden, experts_per_rank)


class _ScatterMoECtx(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
    ]
):
    plan: ScatterPlan
    activation: str


class _ScatterMoE(Function):
    @staticmethod
    def forward(
        ctx: _ScatterMoECtx,
        x: Tensor,
        ids: Tensor,
        score: Tensor,
        gu: Tensor,
        down: Tensor,
        plan: ScatterPlan,
        activation: str,
        scatter_forward: bool,
    ) -> Tensor:
        from .cute_moe_epilogues import expert_epilogues

        assert plan.route is not None
        source, dest, ends = _device_routes(ids, gu.size(0), plan.route)
        slots = torch.where(
            source < 0, -1, (source >> 32) * plan.slots.stride + (source & 0xFFFFFFFF)
        ).int()
        cu = F.pad(ends, (1, 0))
        plan.route.stage(x)
        lx = x.new_empty((source.numel(), x.size(1)))
        width = x.size(1)
        pull_tile = min(8192 if width >= 4096 else 2048, next_power_of_2(width))
        _pull[(lx.size(0), triton.cdiv(x.size(1), pull_tile))](
            plan.route.pointers,
            source,
            lx,
            x.size(1),
            plan.topk,
            pull_tile,
            num_warps=4 if width >= 4096 else 8,
        )
        config = _config(x.device, 256, 256, 2, 1)
        gate, _, _, _ = expert_epilogues(activation)
        f = gate(lx, gu.mT, cu_seqlens_m=cu, config=config, tuned=False)
        act, pre = f["activated"], f["D"]
        y = x.new_empty(x.shape)
        # Keep a private snapshot for differentiable router scores, including
        # when another microbatch subsequently reuses this plan's shared slots.
        snapshot = (
            x.new_empty((score.numel(), x.size(1))) if ctx.needs_input_grad[2] else None
        )
        grid = (x.size(0), triton.cdiv(x.size(1), 512))
        if scatter_forward:
            # The earlier route.stage(x) includes an all-rank fence after the
            # preceding call's readers and before any of these remote writes.
            table, owner = plan.slots.buffers()
            scatter_project(act, down, cu, slots, table)
            plan.route.synchronize()
            _consume[grid](
                owner,
                score,
                y,
                snapshot,
                plan.topk,
                x.size(1),
                512,
                True,
                snapshot is not None,
            )
        else:
            expert_y = _project(act, down.mT, cu, config)
            plan.route.stage(expert_y)
            _pull_sum[grid](
                plan.route.pointers,
                dest,
                score,
                y,
                snapshot if snapshot is not None else y,
                plan.hidden,
                plan.topk,
                True,
                snapshot is not None,
                512,
            )
        ctx.save_for_backward(
            lx, gu, down, cu, pre, act, source, slots, score, snapshot
        )
        ctx.plan = plan
        ctx.activation = activation
        return y

    @staticmethod
    def backward(
        ctx: _ScatterMoECtx, grad: Tensor
    ) -> tuple[
        Tensor | None,
        None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        None,
        None,
        None,
    ]:
        from .cute_moe_epilogues import expert_epilogues
        from .quack import gemm

        lx, gu, down, cu, pre, act, source, slots, score, snapshot = ctx.saved_tensors
        plan = ctx.plan
        if plan.route is None:
            raise RuntimeError("scatter plan closed before backward")
        grad = grad.contiguous()
        # stage() fences previous slot readers on every rank. The synchronize
        # after scatter_project publishes dX before source-side reduction.
        plan.route.stage(grad, score)
        ds = None
        if snapshot is not None:
            ds = torch.empty_like(score)
            _dots[(score.numel(),)](
                grad,
                snapshot,
                ds,
                plan.hidden,
                plan.topk,
                next_power_of_2(plan.hidden),
            )
        dy = torch.empty_like(lx)
        dy_tile = (
            min(8192, next_power_of_2(plan.hidden)) if plan.hidden >= 4096 else 512
        )
        _pull_weighted_dy[(dy.size(0), triton.cdiv(plan.hidden, dy_tile))](
            plan.route.pointers,
            plan.route.weight_pointers,
            source,
            dy,
            plan.hidden,
            plan.topk,
            dy_tile,
        )
        _, _, adjoint, _ = expert_epilogues(ctx.activation)
        dpre = adjoint(
            dy,
            down,
            pre,
            cu_seqlens_m=cu,
            config=_config(dy.device, 256, 256, 2, 1),
            tuned=False,
        )["D"]
        dx = None
        if ctx.needs_input_grad[0]:
            table, owner = plan.slots.buffers()
            scatter_project(dpre, gu.mT, cu, slots, table)
            plan.route.synchronize()
            dx = torch.empty_like(grad)
            _consume[(grad.size(0), triton.cdiv(plan.hidden, 512))](
                owner,
                score,
                dx,
                None,
                plan.topk,
                plan.hidden,
                512,
                False,
                False,
            )
        dw13 = (
            gemm(dpre.T, lx, cu_seqlens_k=cu, tuned=False)
            if ctx.needs_input_grad[3]
            else None
        )
        dw2 = (
            gemm(dy.T, act, cu_seqlens_k=cu, tuned=False)
            if ctx.needs_input_grad[4]
            else None
        )
        return dx, None, ds, dw13, dw2, None, None, None


def scatter_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: Tensor,
    down: Tensor,
    *,
    plan: ScatterPlan,
    activation: str = "swiglu",
    scatter_forward: bool = True,
) -> Tensor:
    """Return BF16 source outputs. All EP ranks must request the same gradients."""
    if plan.route is None:
        raise RuntimeError("scatter plan is closed")
    if not isinstance(scatter_forward, bool):
        raise ValueError("scatter_forward must be a bool")
    if not isinstance(gate_up, torch.Tensor) or not isinstance(down, torch.Tensor):
        raise ValueError("the scatter backend requires BF16 expert tensors")
    e, h = plan.experts_per_rank, plan.hidden
    if (
        x.shape != (plan.tokens, h)
        or ids.shape != (plan.tokens, plan.topk)
        or scores.shape != ids.shape
        or gate_up.ndim != 3
        or down.ndim != 3
        or gate_up.shape != (e, 2 * down.size(2), h)
        or down.shape[:2] != (e, h)
        or down.size(2) % 8
        or ids.dtype not in (torch.int32, torch.int64)
        or scores.dtype != torch.float32
        or any(v.dtype != torch.bfloat16 for v in (x, gate_up, down))
        or any(v.device != plan.slots.device for v in (x, ids, scores, gate_up, down))
    ):
        raise ValueError(
            "expected BF16 sources and trainable expert banks matching the prepared plan"
        )
    return _ScatterMoE.apply(
        x,
        ids,
        scores.contiguous(),
        gate_up,
        down,
        plan,
        activation,
        scatter_forward,
    )
