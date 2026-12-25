"""Blackwell grouped MXFP8 training with [expert, output, input] weights.

Weight codes use one E8M0 scale per 32x32 tile. Forward and dX read these
same codes in the two GEMM orientations. X and dY use 1x32 scales for forward
and dX, and independent 32x1 scales, within each expert, for dW. Forward and dX
return BF16, while dW writes the gradient in the weight's original dtype.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from loom.numerics import DType

from ...autograd import Function, FunctionCtx
from ...blockscaled import MXFP8Buffers, convert
from ...blockscaled.mxfp8 import activation_parts, operand
from ...rounding import RoundingKey
from ..capture import live_moe_rows
from .blockscaled import NativePeerWeight, validate_projection_inputs

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..peer.nvlink import PeerPlan
    from ..peer.pipeline import GateWaves
    from ..peer.replicas import _Replicas


def _weight_operand(master: Tensor, replicas: _Replicas | None) -> BlockScaledOperand:
    if replicas is None:
        return convert(
            master, MXFP8Buffers.empty(master.shape, master.device)
        ).operand()

    def cast(parts: list[Tensor]) -> None:
        convert(master, MXFP8Buffers(*parts))

    # The same symmetric buffer receives dW, potentially in FP32.
    staged = replicas.stage(
        "parameters",
        cast,
        layout=MXFP8Buffers.layout(master.shape),
        min_bytes=master.nbytes,
    )
    return MXFP8Buffers(*staged).operand()


class _RoutedInput(NamedTuple):
    tokens: Tensor
    source: Tensor
    gather: Callable[[Tensor, Tensor], Tensor]
    dest: Tensor | None = None

    def project_packed(
        self, x: Tensor, cu: Tensor, weights: BlockScaledOperand, peer: PeerPlan
    ) -> Tensor:
        """Publish one packed record per token before peers pull their gate rows."""
        from ..peer.gate import gather_gate_up
        from ..peer.rows import pack_source_rows

        assert self.dest is not None
        peer.synchronize()
        pack_source_rows(x.contiguous(), DType.MXFP8, peer, mxfp8_training=True)
        peer.synchronize()
        return gather_gate_up(
            self.source,
            cu,
            NativePeerWeight(weights, DType.MXFP8, DType.MXFP8),
            peer,
            self.dest.size(1),
            gather_stream=peer.gather_stream,
            chunk_rows=peer.gate_chunk_rows,
        )


class _ProjectionCtx(
    FunctionCtx[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
    replicas: _Replicas | None
    regather: Callable[[Tensor, Tensor], Tensor] | None
    plan: PeerPlan | None
    weight_shape: tuple[int, ...]
    weight_dtype: torch.dtype
    grad_key: RoundingKey | None
    live_rows: Tensor | None


class _Projection(Function):
    @staticmethod
    def forward(
        ctx: _ProjectionCtx,
        x: Tensor,
        master: Tensor,
        cu: Tensor,
        bank: MXFP8TrainingWeight,
    ) -> Tensor:
        from ...quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        routed, peer = bank._routed, bank.peer
        ctx.weight_shape = tuple(master.shape)
        ctx.weight_dtype = master.dtype
        ctx.grad_key = bank.grad_key
        ctx.live_rows = live_moe_rows()
        ctx.replicas = bank.replicas
        ctx.plan = peer if routed is not None else None
        dest = routed.dest if routed is not None else None
        ctx.regather = routed.gather if routed is not None and need_dw else None
        # A route checkpoint stores the source and map in place of the
        # vertically cast input. Both casts use the original expert boundaries.
        save_vertical = need_dw and routed is None
        if not x.size(0):
            ctx.save_for_backward(cu, None, None, None, None)
            return x.new_empty((0, master.size(1)))
        with torch.cuda.device(x.device):
            weights = _weight_operand(master, bank.replicas)
            vx = vs = None
            if dest is not None:
                assert routed is not None and peer is not None
                y = routed.project_packed(x, cu, weights, peer)
            elif bank.waves is not None:
                from ..peer.pipeline import project_waves
                from ..peer.projection import project

                def wave(rows: Tensor, local: Tensor, out: Tensor) -> None:
                    q, scales, _, _ = activation_parts(rows, local, True, False)
                    assert q is not None and scales is not None
                    parts = q, scales.view(torch.float8_e8m0fnu), None
                    project(parts, weights, local, out, chunk_rows=rows.size(0))

                y = project_waves(x, master.size(1), bank.waves, wave)
                bank.waves = None
                # Vertical groups for dW start at expert boundaries, even when a
                # wave cuts through a 32-row block. Cast these once after the join.
                if save_vertical:
                    _, _, vx, vs = activation_parts(
                        x, cu, False, True, live_rows=ctx.live_rows
                    )
            else:
                qx, sx, vx, vs = activation_parts(
                    x, cu, True, save_vertical, live_rows=ctx.live_rows
                )
                assert qx is not None and sx is not None
                y = gemm(
                    operand(qx, sx, -1),
                    weights,
                    out=peer.return_rows(x.size(0), master.size(1))
                    if peer is not None and routed is None
                    else None,
                    cu_seqlens_m=cu,
                    tuned=False,
                )
        if routed is not None and need_dw:
            vx, vs = routed.tokens, routed.source
        # FSDP restores the master before backward, including frozen banks.
        ctx.save_for_backward(cu, master if need_dx else None, vx, vs, dest)
        return y

    @staticmethod
    def backward(
        ctx: _ProjectionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        from ...quack import gemm

        cu, master, vx, vs, dest = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        if not grad.size(0):
            dx = grad.new_empty((0, ctx.weight_shape[2])) if need_dx else None
            dw = (
                grad.new_zeros(ctx.weight_shape, dtype=ctx.weight_dtype)
                if need_dw
                else None
            )
            return dx, dw, None, None
        with torch.cuda.device(grad.device):
            qy, sy, vy, ys = activation_parts(
                grad, cu, need_dx, need_dw, ctx.grad_key, ctx.live_rows
            )
            # Regather consumes the same peer buffer as the upcoming dX.
            # Finish its input cast before the GEMM publishes the return.
            if need_dw and ctx.regather is not None:
                assert vx is not None and vs is not None
                x = ctx.regather(vx, vs)
                _, _, vx, vs = activation_parts(
                    x, cu, False, True, live_rows=ctx.live_rows
                )
                del x
            dx = dw = None
            if need_dx:
                assert master is not None and qy is not None and sy is not None
                # Recasting a transposed 32x32 tile preserves its codes and scale.
                dx = gemm(
                    operand(qy, sy, -1),
                    _weight_operand(master.mT, ctx.replicas),
                    out=ctx.plan.return_rows(grad.size(0), ctx.weight_shape[2])
                    if ctx.plan is not None
                    else None,
                    cu_seqlens_m=cu,
                    tuned=False,
                )
                del qy, sy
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
                    out_dtype=ctx.weight_dtype,
                    tuned=False,
                )
                if ctx.replicas is not None:
                    dw = ctx.replicas.pool.reduce(dw, ctx.replicas.ids)
            if dx is not None and dest is not None:
                from ..peer.nvlink import sum_peer_rows

                assert ctx.plan is not None
                ctx.plan.synchronize()
                dx = sum_peer_rows(ctx.plan.pointers, dest, ctx.weight_shape[2])
        return dx, dw, None, None


class MXFP8TrainingWeight:
    """View of an FP32 or BF16 expert bank, quantized afresh per projection.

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
        self.peer: PeerPlan | None = None
        self.waves: GateWaves | None = None
        self._routed: _RoutedInput | None = None

    def with_routed_input(
        self,
        tokens: Tensor,
        source: Tensor,
        gather: Callable[[Tensor, Tensor], Tensor],
        dest: Tensor | None = None,
    ) -> MXFP8TrainingWeight:
        """Remember how to rebuild the input for dW on this dispatch only."""
        bank = copy(self)
        bank._routed = _RoutedInput(tokens, source, gather, dest)
        return bank

    @property
    def shape(self) -> torch.Size:
        if self.replicas is None:
            return self.master.shape
        e, n, k = self.master.shape
        return torch.Size((2 * e, n, k))

    @property
    def device(self) -> torch.device:
        return self.master.device

    def project(self, x: Tensor, cu: Tensor) -> Tensor:
        validate_projection_inputs(x, cu, self.shape, self.device)
        # Keep the master as an explicit autograd input. Only the metadata
        # needed for backward survives this call.
        return _Projection.apply(x, self.master, cu, self)
