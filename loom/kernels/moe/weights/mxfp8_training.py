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
import triton
import triton.language as tl
from torch import Tensor

from ...autograd import Function, FunctionCtx
from ...quantization.mxfp8_wire_cuda import _encode_sr
from ...triton_utils import next_power_of_2

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ...rounding_rng import SeedGenerator
    from ..peer.pipeline import GateWaves
    from ..peer.replicas import _Replicas


@triton.jit
def _power(maximum: tl.tensor, STOCHASTIC: tl.constexpr = False) -> tl.tensor:
    # RNE maps 464 to 448. Stochastic rounding needs both neighbors finite.
    limit: tl.constexpr = 0x600000 if STOCHASTIC else 0x680000
    bits = maximum.to(tl.int32, bitcast=True)
    p = ((bits >> 23) & 255) - 127 - 8 + ((bits & 0x7FFFFF) > limit)
    return tl.minimum(127, tl.maximum(-127, p))


@triton.jit
def _codes(
    x: tl.tensor, power: tl.tensor, state: tl.tensor = None, first: tl.tensor = 0
) -> tl.tensor:
    # _power bounds finite values within E4M3's rounding range. Build the
    # reciprocal E8M0 scale directly and propagate nonfinite inputs as NaN.
    inv = ((127 - power) << 23).to(tl.float32, bitcast=True)
    v = tl.where(tl.abs(x) < float("inf"), x * inv, float("nan"))
    if state is not None:
        codes = _encode_sr(v, state, first, x.numel)
        return tl.reshape(codes, x.shape).to(tl.float8e4nv, bitcast=True)
    return v.to(tl.float8e4nv)


@triton.jit
def _scale_index(row: tl.tensor, group: tl.tensor, tiles_k: tl.tensor) -> tl.tensor:
    # Physical CUTLASS scale layout [m_tile, k_tile, 32, 4, 4].
    return (
        ((row.to(tl.int64) // 128) * tiles_k + group // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + group % 4
    )


def _scales(shape: tuple[int, ...], device: torch.device) -> Tensor:
    # A complete 512-byte atom can be loaded even at the matrix edge.
    return torch.zeros((*shape, 32, 4, 4), dtype=torch.uint8, device=device)


@triton.jit
def _cast_weight(
    W: tl.tensor,
    Q: tl.tensor,
    QT: tl.tensor,
    S: tl.tensor,
    ST: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    ADJOINT: tl.constexpr,
) -> None:
    nb, kb, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    n = nb.to(tl.int64) * 32 + tl.arange(0, 32)
    k = kb.to(tl.int64) * 32 + tl.arange(0, 32)
    x = tl.load(W + expert * WS0 + n[:, None] * WS1 + k[None, :] * WS2).to(tl.float32)
    row_max = tl.max(tl.abs(x), 1)
    p = _power(tl.max(row_max, 0))
    q = _codes(x, p)
    tl.store(Q + expert * N * K + n[:, None] * K + k[None, :], q)
    sk = tl.cdiv(K, 128)
    sn = tl.cdiv(N, 128)
    sf_base = expert * sn * sk * 512
    tl.store(S + sf_base + _scale_index(n, kb, sk), (p + 127).to(tl.uint8))
    if ADJOINT:
        tl.store(QT + expert * K * N + k[None, :] * N + n[:, None], q)
        tl.store(ST + sf_base + _scale_index(k, nb, sn), (p + 127).to(tl.uint8))


def _weight_parts(
    master: Tensor, adjoint: bool
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    e, n, k = master.shape
    q = torch.empty((e, n, k), dtype=torch.float8_e4m3fn, device=master.device)
    sn, sk = triton.cdiv(n, 128), triton.cdiv(k, 128)
    sf = _scales((e, sn, sk), master.device)
    qt = torch.empty((e, k, n), dtype=q.dtype, device=q.device) if adjoint else None
    st = _scales((e, sk, sn), master.device) if adjoint else None
    _cast_weight[(n // 32, k // 32, e)](
        master, q, qt, sf, st, n, k, *master.stride(), adjoint, num_warps=1
    )
    return q, sf, qt, st


@triton.jit
def _cast_activation(
    X: tl.tensor,
    Cu: tl.tensor,
    QH: tl.tensor,
    SH: tl.tensor,
    QV: tl.tensor,
    SV: tl.tensor,
    state: tl.tensor,
    K: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    V_SCALE_K: tl.constexpr,
    HORIZONTAL: tl.constexpr,
    VERTICAL: tl.constexpr,
) -> None:
    # Give each expert disjoint 32-row blocks, including a zero dummy block
    # for empty experts. The launch size and all index work stay on device.
    mb, kb = tl.program_id(0), tl.program_id(1)
    ex = tl.arange(0, E_PAD)
    starts = tl.load(Cu + ex, ex < E, 0x7FFFFFFF)
    expert = tl.sum(((starts // 32 + ex <= mb) & (ex < E)).to(tl.int32), 0) - 1
    start, end = tl.load(Cu + expert), tl.load(Cu + expert + 1)
    first = start // 32 + expert
    row = start + (mb - first) * 32 + tl.arange(0, 32)
    col = kb * 32 + tl.arange(0, 32)
    x = tl.load(
        X + row[:, None].to(tl.int64) * X0 + col[None, :] * X1, row[:, None] < end, 0
    ).to(tl.float32)
    # Independent Philox blocks for each 32x32 tile and each orientation.
    block = (mb.to(tl.int64) * (K // 32) + kb) * (32 * 32 // 16)
    if HORIZONTAL:
        h = _power(tl.max(tl.abs(x), 1), state is not None)
        tl.store(
            QH + row[:, None].to(tl.int64) * K + col[None, :],
            _codes(x, h[:, None], state, block),
            row[:, None] < end,
        )
        hrow = (start // 128 + expert) * 128 + row - start
        tl.store(
            SH + _scale_index(hrow, kb, tl.cdiv(K, 128)),
            (h + 127).to(tl.uint8),
            row < end,
        )
    if VERTICAL:
        if HORIZONTAL:
            block += tl.num_programs(0).to(tl.int64) * (32 * K // 16)
        v = _power(tl.max(tl.abs(x), 0), state is not None)
        padded_row = mb * 32 + tl.arange(0, 32)
        tl.store(
            QV + padded_row[:, None].to(tl.int64) * K + col[None, :],
            _codes(x, v[None, :], state, block),
        )
        vgroup = (first // 4 + expert) * 4 + mb - first
        tl.store(SV + _scale_index(col, vgroup, V_SCALE_K), (v + 127).to(tl.uint8))


def _activation_parts(
    x: Tensor,
    cu: Tensor,
    horizontal: bool,
    vertical: bool,
    rng: SeedGenerator | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    m, k = x.shape
    e = cu.numel() - 1
    blocks = m // 32 + e
    scale_v_k = triton.cdiv(blocks, 4) + e - 1
    qv = (
        torch.empty((blocks * 32, k), device=x.device, dtype=torch.float8_e4m3fn)
        if vertical
        else None
    )
    sv = _scales((1, triton.cdiv(k, 128), scale_v_k), x.device) if vertical else None
    qh = (
        torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
        if horizontal
        else None
    )
    sh = (
        _scales((1, triton.cdiv(m, 128) + e - 1, triton.cdiv(k, 128)), x.device)
        if horizontal
        else None
    )
    state = None
    if rng is not None:
        # Reserve the padded grid, including empty experts, without reading cu.
        draws = blocks * 32 * k * (horizontal + vertical)
        state = rng.reserve_rounding(draws).device_state(draws, x.device)
    _cast_activation[(blocks, k // 32)](
        x,
        cu,
        qh,
        sh,
        qv,
        sv,
        state,
        k,
        *x.stride(),
        e,
        next_power_of_2(e),
        scale_v_k,
        horizontal,
        vertical,
        num_warps=1,
    )
    return qh, sh, qv, sv


def _operand(q: Tensor, s: Tensor, axis: int) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand

    return BlockScaledOperand.from_parts(
        q, s.view(torch.float8_e8m0fnu), "mxfp8_e4m3", quant_dim=axis
    )


def _peer_weight(master: Tensor, replicas: _Replicas) -> tuple[Tensor, Tensor]:
    # Cast only home experts. A 32x32 tile has one deterministic scale, so
    # casting master.mT in backward reproduces the original adjoint exactly.
    q, scales, _, _ = _weight_parts(master, False)
    # The same scratch receives guest dW, which can be FP32. Reserve it
    # before capture so backward never has to grow the symmetric allocation.
    staged, sf = replicas.stage("parameters", [q, scales], min_bytes=master.nbytes)
    return staged, sf


class _RoutedInput(NamedTuple):
    tokens: Tensor
    source: Tensor
    gather: Callable[[Tensor, Tensor], Tensor]


class _ProjectionCtx(
    FunctionCtx[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]
):
    replicas: _Replicas | None
    regather: Callable[[Tensor, Tensor], Tensor] | None
    weight_shape: tuple[int, ...]
    weight_dtype: torch.dtype
    grad_rng: SeedGenerator | None


class _Projection(Function):
    @staticmethod
    def forward(
        ctx: _ProjectionCtx,
        x: Tensor,
        master: Tensor,
        cu: Tensor,
        waves: GateWaves | None,
        grad_rng: SeedGenerator | None,
        replicas: _Replicas | None,
        routed: _RoutedInput | None,
    ) -> Tensor:
        from ...quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        ctx.weight_shape = tuple(master.shape)
        ctx.weight_dtype = master.dtype
        ctx.grad_rng = grad_rng
        ctx.replicas = replicas
        ctx.regather = routed.gather if routed is not None and need_dw else None
        # A route checkpoint stores the source and map in place of the
        # vertically cast input. Both casts use the original expert boundaries.
        save_vertical = need_dw and routed is None
        if not x.size(0):
            ctx.save_for_backward(cu, None, None, None, None, None)
            return x.new_empty((0, master.size(1)))
        with torch.cuda.device(x.device):
            if replicas is None:
                qw, sw, qt, st = _weight_parts(master, need_dx and not need_dw)
            else:
                qw, sw = _peer_weight(master, replicas)
                qt = st = None
            weights = _operand(qw.mT, sw, -2)
            if waves:
                from loom.numerics import DType

                from ..peer.gate import gate_mm
                from ..peer.pipeline import project_waves

                def project(rows: Tensor, local: Tensor, out: Tensor) -> None:
                    qx, sx, _, _ = _activation_parts(rows, local, True, False)
                    assert qx is not None and sx is not None
                    gate_mm(
                        qx,
                        weights.qdata,
                        local,
                        out,
                        fmt=DType.MXFP8,
                        scales=sx.view(torch.float8_e8m0fnu),
                        weight_scales=weights.scale,
                    )

                y = project_waves(x, master.size(1), waves, project)
                # Vertical groups for dW start at expert boundaries, even when a
                # wave cuts through a 32-row block. Cast these once after the join.
                vx = vs = None
                if save_vertical:
                    _, _, vx, vs = _activation_parts(x, cu, False, True)
            else:
                qx, sx, vx, vs = _activation_parts(x, cu, True, save_vertical)
                assert qx is not None and sx is not None
                y = gemm(_operand(qx, sx, -1), weights, cu_seqlens_m=cu, tuned=False)
        # FSDP restores the trainable master before backward. Recasting a
        # 32x32 tile in transposed order gives the same codes and scale.
        home = master if need_dx and qt is None else None
        if routed is not None and need_dw:
            vx, vs = routed.tokens, routed.source
        ctx.save_for_backward(cu, qt, st, vx, vs, home)
        return y

    @staticmethod
    def backward(
        ctx: _ProjectionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None, None, None]:
        from ...quack import gemm

        cu, qt, st, vx, vs, home = ctx.saved_tensors
        replicas = ctx.replicas
        need_dx, need_dw = ctx.needs_input_grad[:2]
        if not grad.size(0):
            return (
                grad.new_empty((0, ctx.weight_shape[2])) if need_dx else None,
                grad.new_zeros(ctx.weight_shape, dtype=ctx.weight_dtype)
                if need_dw
                else None,
                None,
                None,
                None,
                None,
                None,
            )
        with torch.cuda.device(grad.device):
            qy, sy, vy, ys = _activation_parts(grad, cu, need_dx, need_dw, ctx.grad_rng)
            dx = dw = None
            if need_dx:
                if replicas is not None:
                    assert home is not None
                    qt, st = _peer_weight(home.mT, replicas)
                elif home is not None:
                    qt, st, _, _ = _weight_parts(home.mT, False)
                assert qy is not None and sy is not None
                assert qt is not None and st is not None
                dx = gemm(
                    _operand(qy, sy, -1),
                    _operand(qt.mT, st, -2),
                    cu_seqlens_m=cu,
                    tuned=False,
                )
                del qt, st, qy, sy
            if need_dw:
                assert vy is not None and ys is not None
                assert vx is not None and vs is not None
                if ctx.regather is not None:
                    x = ctx.regather(vx, vs)
                    _, _, vx, vs = _activation_parts(x, cu, False, True)
                    del x
                    assert vx is not None and vs is not None
                padded = (
                    cu // 32
                    + torch.arange(cu.numel(), device=cu.device, dtype=cu.dtype)
                ) * 32
                dw = gemm(
                    _operand(vy.T, ys, -1),
                    _operand(vx, vs, -2),
                    cu_seqlens_k=padded,
                    out_dtype=ctx.weight_dtype,
                    tuned=False,
                )
                if replicas is not None:
                    dw = replicas.pool.reduce(dw, replicas.ids)
        return dx, dw, None, None, None, None, None


class MXFP8TrainingWeight:
    """View of an FP32 or BF16 expert bank, quantized afresh per projection.

    Pass two such banks to loom.layers.run_moe. The same master can be
    shared across calls, and the returned gradient accumulates on that tensor.
    No quantized state can outlive an optimizer update. Frozen masters skip
    saved vertical X and dW. A forward with dX disabled skips the W transpose.
    With grad_rng, both dY orientations use independent stochastic rounding.
    """

    native_blockscaled = True

    def __init__(
        self,
        master: Tensor,
        *,
        grad_rng: SeedGenerator | None = None,
        replicas: _Replicas | None = None,
    ) -> None:
        if (
            master.ndim != 3
            or master.dtype not in (torch.float32, torch.bfloat16)
            or not master.is_cuda
        ):
            raise ValueError("expected a CUDA FP32 or BF16 [experts,output,input] bank")
        if grad_rng is not None and grad_rng.device != master.device:
            raise ValueError("gradient RNG and expert bank must be on the same device")
        if min(master.shape) < 1 or any(w % 32 for w in master.shape[1:]):
            raise ValueError(
                "MXFP8 training requires positive dimensions and input/output widths divisible by 32"
            )
        if torch.cuda.get_device_capability(master.device)[0] != 10:
            raise ValueError("MXFP8 training requires a Blackwell SM100/SM103 GPU")
        self.master = master
        self.grad_rng = grad_rng
        self.replicas = replicas
        self._routed: _RoutedInput | None = None

    def with_routed_input(
        self, tokens: Tensor, source: Tensor, gather: Callable[[Tensor, Tensor], Tensor]
    ) -> MXFP8TrainingWeight:
        """Remember how to rebuild the input for dW on this dispatch only."""
        bank = copy(self)
        bank._routed = _RoutedInput(tokens, source, gather)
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

    def project(
        self, x: Tensor, cu: Tensor, *, waves: GateWaves | None = None
    ) -> Tensor:
        if (
            x.ndim != 2
            or x.size(1) != self.shape[-1]
            or x.device != self.device
            or x.dtype != torch.bfloat16
            or cu.shape != (self.shape[0] + 1,)
            or cu.device != x.device
            or cu.dtype != torch.int32
            or not cu.is_contiguous()
        ):
            raise ValueError(
                "expected BF16 rows and contiguous int32 cumulative offsets on the master device"
            )
        return _Projection.apply(
            x, self.master, cu, waves, self.grad_rng, self.replicas, self._routed
        )
