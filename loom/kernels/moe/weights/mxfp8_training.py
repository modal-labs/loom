"""Blackwell grouped MXFP8 training with [expert, output, input] weights.

Weight codes use one E8M0 scale per 32x32 tile. Forward and dX read these
same codes in the two GEMM orientations. X and dY use 1x32 scales for forward
and dX, and independent 32x1 scales, within each expert, for dW. Forward and dX
return BF16, while dW uses the weight's gradient dtype.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.block_scaled_tensor import MXFP8Parameter
from loom.numerics import DType

from ...autograd import Function, FunctionCtx
from ...blockscaled import MXFP8Buffers, convert
from ...blockscaled.mxfp8 import activation_parts, operand
from ...rounding import RoundingKey
from ..capture import live_moe_rows
from .blockscaled import NativePeerWeight, validate_projection_inputs

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..peer.native import NativePeerPlan
    from ..peer.pipeline import GateWaves
    from ..peer.projection import PackedRows
    from ..peer.replicas import _Replicas
    from ..routing.rows import ExpertRoutes


def _weight_operand(
    master: Tensor, replicas: _Replicas | None, *, transpose: bool = False
) -> BlockScaledOperand:
    values = master.blocks if isinstance(master, MXFP8Parameter) else master
    if transpose:
        values = values.mT
    if replicas is None:
        if isinstance(master, MXFP8Parameter):
            return MXFP8Buffers(
                values.contiguous(), master.gemm_scales(transpose=transpose)
            ).operand()
        return convert(
            values, MXFP8Buffers.empty(values.shape, values.device)
        ).operand()

    def cast(parts: list[Tensor]) -> None:
        if isinstance(master, MXFP8Parameter):
            parts[0].copy_(values)
            parts[1].copy_(master.gemm_scales(transpose=transpose))
        else:
            convert(values, MXFP8Buffers(*parts))

    # The same symmetric buffer receives dW, potentially in FP32.
    grad_dtype = torch.float32 if isinstance(master, MXFP8Parameter) else master.dtype
    staged = replicas.stage(
        "parameters",
        cast,
        layout=MXFP8Buffers.layout(values.shape),
        min_bytes=values.numel() * grad_dtype.itemsize,
    )
    return MXFP8Buffers(*staged).operand()


class MXFP8ProjectionState:
    """Keep casting metadata without holding an FSDP master across forward and backward.

    Local and peer projections share the casts and weight-gradient GEMM.
    The caller saves the master and vertical input through saved-tensor hooks.
    """

    def __init__(self, bank: MXFP8TrainingWeight) -> None:
        self.weight_shape = tuple(bank.master.shape)
        self.weight_dtype = (
            torch.float32
            if isinstance(bank.master, MXFP8Parameter)
            else bank.master.dtype
        )
        self.grad_key = bank.grad_key
        self.live_rows = live_moe_rows()
        self.replicas = bank.replicas

    def pack_down(
        self,
        x: Tensor,
        master: Tensor,
        cu: Tensor,
        *,
        save_vertical: bool,
    ) -> tuple[PackedRows, BlockScaledOperand, Tensor | None, Tensor | None]:
        """Prepare the same Down operands for scatter and local score replay."""
        weights = _weight_operand(master, self.replicas)
        q, scales, vx, vs = activation_parts(
            x, cu, True, save_vertical, live_rows=self.live_rows
        )
        assert q is not None and scales is not None
        rows = q, scales.view(torch.float8_e8m0fnu), None
        return rows, weights, vx, vs

    def gradients(
        self,
        grad: Tensor,
        cu: Tensor,
        master: Tensor | None,
        vx: Tensor | None,
        vs: Tensor | None,
        *,
        need_dx: bool,
        need_dw: bool,
        plan: NativePeerPlan | None = None,
        source: Tensor | None = None,
        topk: int = 0,
    ) -> tuple[Tensor | None, Tensor | None]:
        from ...quack import gemm

        if not grad.size(0):
            dx = grad.new_empty((0, self.weight_shape[2])) if need_dx else None
            dw = (
                grad.new_zeros(self.weight_shape, dtype=self.weight_dtype)
                if need_dw
                else None
            )
            return dx, dw
        # Keep the replayed vertical cast here so it can be freed before
        # reducing dW. A caller holding it would overlap both allocations.
        if need_dw and source is not None and vs is None:
            assert vx is not None
            if plan is None:
                rows = vx.index_select(0, source // topk)
            else:
                from ..peer.nvlink import regather_rows

                rows = regather_rows(vx, source, topk=topk, plan=plan.route)
            _, _, vx, vs = activation_parts(
                rows, cu, False, True, live_rows=self.live_rows
            )
            del rows
        with torch.cuda.device(grad.device):
            qy, sy, vy, ys = activation_parts(
                grad, cu, need_dx, need_dw, self.grad_key, self.live_rows
            )
            dx = dw = None
            if need_dx:
                assert master is not None and qy is not None and sy is not None
                # Recasting a transposed 32x32 tile preserves its codes and scale.
                adjoint = _weight_operand(master, self.replicas, transpose=True)
                if plan is None:
                    dx = gemm(
                        operand(qy, sy, -1), adjoint, cu_seqlens_m=cu, tuned=False
                    )
                else:
                    from ..peer.projection import scatter

                    assert source is not None
                    parts = qy, sy.view(torch.float8_e8m0fnu), None
                    dx = scatter(parts, adjoint, cu, source, plan)
                    del parts
                # Release the transposed weight cast before allocating dW.
                del adjoint, qy, sy
            if need_dw:
                assert vy is not None and ys is not None
                assert vx is not None and vs is not None
                padded = (
                    cu // 32
                    + torch.arange(cu.numel(), device=cu.device, dtype=cu.dtype)
                ) * 32
                dw = gemm(
                    operand(vy.T, ys, -1),
                    operand(vx, vs, -2),
                    cu_seqlens_k=padded,
                    out_dtype=self.weight_dtype,
                    tuned=False,
                )
                # Release both vertical casts before reducing the replica gradients.
                del vx, vs, vy, ys
                if self.replicas is not None:
                    dw = self.replicas.pool.reduce(dw, self.replicas.ids)
        return dx, dw


def _project_wave(
    weight: BlockScaledOperand, rows: Tensor, cu: Tensor, out: Tensor
) -> None:
    from ..peer.projection import project

    q, scales, _, _ = activation_parts(rows, cu, True, False)
    assert q is not None and scales is not None
    inputs = q, scales.view(torch.float8_e8m0fnu), None
    project(inputs, weight, cu, out, chunk_rows=rows.size(0))


class _MXFP8ProjectionCtx(
    FunctionCtx[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
    state: MXFP8ProjectionState
    plan: NativePeerPlan | None
    topk: int


class MXFP8Projection(Function):
    """Project local rows or dispatch a routed gate and return dX to its owners.

    Save the vertical input cast for dW unless route checkpointing lets us
    regenerate it from one BF16 row per token. Peer Down shares the casting
    and gradient math but owns its weighted combine and score gradients.
    """

    @staticmethod
    def forward(
        ctx: _MXFP8ProjectionCtx,
        x: Tensor,
        master: Tensor,
        cu: Tensor,
        bank: MXFP8TrainingWeight,
        routes: ExpertRoutes | None,
        waves: GateWaves | None,
    ) -> Tensor:
        from ...quack import gemm
        from ..peer.dispatch import dispatch_packed
        from ..peer.nvlink import gather_rows
        from ..peer.pipeline import project_waves

        need_dx, need_dw = ctx.needs_input_grad[:2]
        state = ctx.state = MXFP8ProjectionState(bank)
        plan = ctx.plan = routes.peer if routes is not None else None
        ctx.topk = routes.topk if routes is not None else 0
        source = routes.source if routes is not None else None
        dest = routes.dest if routes is not None and plan is None else None
        checkpoint = routes is not None and (plan is None or plan.regather_inputs)
        save_vertical = need_dw and not checkpoint
        if not x.size(0):
            ctx.save_for_backward(cu, None, None, None, None, None)
            return x.new_empty((0, master.size(1)))
        with torch.cuda.device(x.device):
            weights = _weight_operand(master, bank.replicas)
            rows = x
            chunk = plan.gate_chunk_rows if plan is not None else None
            pipeline = (
                chunk is not None and source is not None and source.numel() > chunk
            )
            packed = checkpoint and (plan is None or (pipeline and x.size(1) >= 64))
            if plan is not None and not packed:
                assert source is not None
                plan.route.stage(x)
                rows, _, waves = gather_rows(
                    x, None, source, plan.topk, plan.route, cu if pipeline else None
                )
            vx = vs = None
            if packed:
                assert routes is not None
                gate = NativePeerWeight(weights, DType.MXFP8, DType.MXFP8)
                y, _ = dispatch_packed(
                    x, None, routes, cu, gate, None, mxfp8_training=True
                )
            elif waves is not None:
                y = project_waves(
                    rows, master.size(1), waves, partial(_project_wave, weights)
                )
                # Vertical casts must respect expert boundaries across waves.
                if save_vertical:
                    _, _, vx, vs = activation_parts(
                        rows, cu, False, True, live_rows=state.live_rows
                    )
            else:
                qx, sx, vx, vs = activation_parts(
                    rows, cu, True, save_vertical, live_rows=state.live_rows
                )
                assert qx is not None and sx is not None
                y = gemm(operand(qx, sx, -1), weights, cu_seqlens_m=cu, tuned=False)
        if checkpoint and need_dw:
            vx, vs = x, None
        ctx.save_for_backward(cu, master if need_dx else None, vx, vs, source, dest)
        return y

    @staticmethod
    def backward(ctx: _MXFP8ProjectionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        cu, master, vx, vs, source, dest = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx, dw = ctx.state.gradients(
            grad,
            cu,
            master,
            vx,
            vs,
            need_dx=need_dx,
            need_dw=need_dw,
            plan=ctx.plan,
            source=source,
            topk=ctx.topk,
        )
        if dx is not None and ctx.plan is not None:
            from ..routing.gather import sum_gradients

            dx = sum_gradients(dx, ctx.topk)
        elif dx is not None and dest is not None:
            from ..routing.gather import gather_sum

            dx = gather_sum(dx, dest, ctx.topk)
        return dx, dw, None, None, None, None


class MXFP8TrainingWeight:
    """View of a trainable packed MXFP8 or dense expert bank.

    Pass two such banks to loom.layers.run_moe. The same master can be
    shared across calls, and the returned gradient accumulates on that tensor.
    No quantized state can outlive an optimizer update. Frozen masters skip
    saved vertical X and dW. Only dX materializes the weight transpose.
    With grad_key, both dY orientations use independent stochastic rounding.
    """

    native_blockscaled = True

    def __init__(
        self,
        master: Tensor,
        *,
        grad_key: RoundingKey | None = None,
        replicas: _Replicas | None = None,
    ) -> None:
        if (
            master.ndim != 3
            or master.dtype not in (torch.float32, torch.bfloat16)
            or not master.is_cuda
        ):
            raise ValueError("expected a CUDA FP32 or BF16 [experts,output,input] bank")
        if grad_key is not None and grad_key.device != master.device:
            raise ValueError("rounding key and expert bank must be on the same device")
        if min(master.shape) < 1 or any(w % 32 for w in master.shape[1:]):
            raise ValueError(
                "MXFP8 training requires positive dimensions and input/output widths divisible by 32"
            )
        if torch.cuda.get_device_capability(master.device)[0] != 10:
            raise ValueError("MXFP8 training requires a Blackwell SM100/SM103 GPU")
        self.master = master
        self.grad_key = grad_key
        self.replicas = replicas

    @property
    def shape(self) -> torch.Size:
        if self.replicas is None:
            return self.master.shape
        e, n, k = self.master.shape
        return torch.Size((2 * e, n, k))

    @property
    def device(self) -> torch.device:
        return self.master.device

    def project(
        self,
        x: Tensor,
        cu: Tensor,
        *,
        routes: ExpertRoutes | None = None,
        waves: GateWaves | None = None,
    ) -> Tensor:
        """Project expert rows, or dispatch source tokens for a routed gate."""
        validate_projection_inputs(x, cu, self.shape, self.device)
        return MXFP8Projection.apply(x, self.master, cu, self, routes, waves)
