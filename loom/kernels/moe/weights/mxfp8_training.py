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
from ...mxfp8_wire_cuda import _encode_sr
from ...triton_utils import next_power_of_2

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ...rounding_rng import SeedGenerator
    from ..peer.nvlink import PeerPlan
    from ..peer.pipeline import GateWaves
    from ..peer.replicas import _Replicas


@triton.jit
def _power(maximum: tl.tensor, STOCHASTIC: tl.constexpr = False) -> tl.tensor:
    # RNE maps 464 to 448. Stochastic rounding needs both neighbors finite.
    limit: tl.constexpr = 0x600000 if STOCHASTIC else 0x680000
    # Adding the complement carries into the exponent precisely when the
    # mantissa exceeds the limit. Even a carry from exponent 255 gives 121.
    magnitude = maximum.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    carry: tl.constexpr = 0x7FFFFF - limit
    exponent = ((magnitude + carry) >> 23).to(tl.int32)
    return tl.maximum(-127, exponent - 135)


@triton.jit
def _codes(
    x: tl.tensor,
    power: tl.tensor,
    state: tl.tensor = None,
    first: tl.tensor = 0,
    TILES: tl.constexpr = 1,
) -> tl.tensor:
    # _power bounds finite values within E4M3's rounding range. Build the
    # reciprocal E8M0 scale directly and propagate nonfinite inputs as NaN.
    inv = ((127 - power) << 23).to(tl.float32, bitcast=True)
    # IEEE fma(x, 0, x) preserves finite x, including signed zero, and
    # maps infinities to NaN. This step is shared by both orientations.
    clean = tl.fma(x, tl.full(x.shape, 0.0, tl.float32), x)
    v = clean * inv
    if state is not None:
        # Only grouped casts merge independent 32x32 Philox streams.
        # Dense casts consume the entire block in row-major order.
        if TILES > 1:
            packed = tl.permute(v.reshape(32, TILES, 32), 1, 0, 2)
            codes = _encode_sr(packed, state, first, x.numel)
            codes = tl.permute(codes.reshape(TILES, 32, 32), 1, 0, 2)
        else:
            codes = _encode_sr(v, state, first, x.numel)
        return codes.reshape(x.shape).to(tl.float8e4nv, bitcast=True)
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
    kb, nb, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    ROWS: tl.constexpr = 2 if N % 64 == 0 else 1
    n = nb.to(tl.int64) * (32 * ROWS) + tl.arange(0, 32 * ROWS)
    k = kb.to(tl.int64) * 32 + tl.arange(0, 32)
    x = tl.load(W + expert * WS0 + n[:, None] * WS1 + k[None, :] * WS2).to(tl.float32)
    # Two adjacent output tiles share an address calculation and keep
    # separate 32x32 scales. The transpose sees the same logical tiles.
    row_max = tl.max(tl.abs(x), 1)
    p = _power(tl.max(row_max.reshape(ROWS, 32), 1))
    q = _codes(x.reshape(ROWS, 32, 32), p[:, None, None]).reshape(ROWS * 32, 32)
    tl.store(Q + expert * N * K + n[:, None] * K + k[None, :], q)
    sk = tl.cdiv(K, 128)
    sn = tl.cdiv(N, 128)
    sf_base = expert * sn * sk * 512
    scale = tl.broadcast_to(p[:, None], (ROWS, 32)).reshape(ROWS * 32)
    tl.store(S + sf_base + _scale_index(n, kb, sk), (scale + 127).to(tl.uint8))
    if ADJOINT:
        tl.store(QT + expert * K * N + k[None, :] * N + n[:, None], q)
        groups = nb * ROWS + tl.arange(0, ROWS)
        tl.store(
            ST + sf_base + _scale_index(k[:, None], groups[None, :], sn),
            (p[None, :] + 127).to(tl.uint8),
        )


def _weight_parts(
    master: Tensor, adjoint: bool, replicas: _Replicas | None = None
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    e, n, k = master.shape
    sn, sk = triton.cdiv(n, 128), triton.cdiv(k, 128)
    dtype = torch.float8_e4m3fn
    qt = torch.empty((e, k, n), dtype=dtype, device=master.device) if adjoint else None
    st = _scales((e, sk, sn), master.device) if adjoint else None

    def cast(parts: list[Tensor]) -> None:
        q, sf = parts
        if n % 128 or k % 128:
            sf.zero_()
        grid = (k // 32, n // (64 if n % 64 == 0 else 32), e)
        _cast_weight[grid](
            master, q, qt, sf, st, n, k, *master.stride(), adjoint, num_warps=1
        )

    layout = [((e, n, k), dtype), ((e, sn, sk, 32, 4, 4), torch.uint8)]
    if replicas is None:
        parts = [
            torch.empty(shape, dtype=dt, device=master.device) for shape, dt in layout
        ]
        cast(parts)
    else:
        # The same symmetric buffer receives dW, potentially in FP32.
        parts = replicas.build("parameters", layout, cast, min_bytes=master.nbytes)
    return parts[0], parts[1], qt, st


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
    TILES: tl.constexpr = 2 if K % 64 == 0 else 1
    WIDTH: tl.constexpr = TILES * 32
    pid = tl.program_id(0)
    mb, kb = pid // (K // WIDTH), pid % (K // WIDTH) * TILES
    ex = tl.arange(0, E_PAD)
    starts = tl.load(Cu + ex, ex < E, 0x7FFFFFFF)
    expert = tl.sum(((starts // 32 + ex <= mb) & (ex < E)).to(tl.int32), 0) - 1
    start, end = tl.load(Cu + expert), tl.load(Cu + expert + 1)
    first = start // 32 + expert
    row = start + (mb - first) * 32 + tl.arange(0, 32)
    col = kb * 32 + tl.arange(0, WIDTH)
    x = tl.load(
        X + row[:, None].to(tl.int64) * X0 + col[None, :] * X1, row[:, None] < end, 0
    ).to(tl.float32)
    # Independent Philox blocks for each 32x32 tile and each orientation.
    block = (mb.to(tl.int64) * (K // 32) + kb) * (32 * 32 // 16)
    if HORIZONTAL:
        h = _power(tl.max(tl.abs(x).reshape(32, TILES, 32), 2), state is not None)
        tl.store(
            QH + row[:, None].to(tl.int64) * K + col[None, :],
            _codes(
                x.reshape(32, TILES, 32), h[:, :, None], state, block, TILES
            ).reshape(32, WIDTH),
            row[:, None] < end,
        )
        hrow = (start // 128 + expert) * 128 + row - start
        tl.store(
            SH
            + _scale_index(
                hrow[:, None], kb + tl.arange(0, TILES)[None, :], tl.cdiv(K, 128)
            ),
            (h + 127).to(tl.uint8),
            row[:, None] < end,
        )
    if VERTICAL:
        if HORIZONTAL:
            block += tl.num_programs(0).to(tl.int64) * (32 * WIDTH // 16)
        v = _power(tl.max(tl.abs(x), 0), state is not None)
        padded_row = mb * 32 + tl.arange(0, 32)
        tl.store(
            QV + padded_row[:, None].to(tl.int64) * K + col[None, :],
            _codes(x, v[None, :], state, block, TILES),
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
    _cast_activation[(blocks * (k // (64 if k % 64 == 0 else 32)),)](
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


class _RoutedInput(NamedTuple):
    tokens: Tensor
    source: Tensor
    gather: Callable[[Tensor, Tensor], Tensor]
    dest: Tensor | None = None


class _ProjectionCtx(
    FunctionCtx[
        Tensor,
        Tensor | None,
        Tensor | None,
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
    grad_rng: SeedGenerator | None


class _Projection(Function):
    @staticmethod
    def forward(
        ctx: _ProjectionCtx,
        x: Tensor,
        master: Tensor,
        cu: Tensor,
        waves: GateWaves | None,
        bank: MXFP8TrainingWeight,
    ) -> Tensor:
        from ...quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        routed, peer = bank._routed, bank.peer
        ctx.weight_shape = tuple(master.shape)
        ctx.weight_dtype = master.dtype
        ctx.grad_rng = bank.grad_rng
        ctx.replicas = bank.replicas
        ctx.plan = peer if routed is not None else None
        dest = routed.dest if routed is not None else None
        ctx.regather = routed.gather if routed is not None and need_dw else None
        # A route checkpoint stores the source and map in place of the
        # vertically cast input. Both casts use the original expert boundaries.
        save_vertical = need_dw and routed is None
        if not x.size(0):
            ctx.save_for_backward(cu, None, None, None, None, None, None)
            return x.new_empty((0, master.size(1)))
        with torch.cuda.device(x.device):
            qw, sw, qt, st = _weight_parts(
                master, need_dx and not need_dw and bank.replicas is None, bank.replicas
            )
            weights = _operand(qw.mT, sw, -2)
            if dest is not None:
                from loom.numerics import DType

                from ..peer.gate import gather_gate_up
                from ..peer.rows import pack_source_rows
                from .blockscaled import NativeMXFP8Weight

                assert routed is not None and peer is not None
                peer.synchronize()
                pack_source_rows(x.contiguous(), DType.MXFP8, peer, mxfp8_training=True)
                peer.synchronize()
                y = gather_gate_up(
                    routed.source,
                    cu,
                    NativeMXFP8Weight(weights, None),
                    peer,
                    dest.size(1),
                    gather_stream=peer.gather_stream,
                    chunk_rows=peer.gate_chunk_rows,
                )
                vx = vs = None
            elif waves:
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
                y = gemm(
                    _operand(qx, sx, -1),
                    weights,
                    out=peer.return_rows(x.size(0), master.size(1))
                    if peer is not None and routed is None
                    else None,
                    cu_seqlens_m=cu,
                    tuned=False,
                )
        # FSDP restores the trainable master before backward. Recasting a
        # 32x32 tile in transposed order gives the same codes and scale.
        home = master if need_dx and qt is None else None
        if routed is not None and need_dw:
            vx, vs = routed.tokens, routed.source
        ctx.save_for_backward(cu, qt, st, vx, vs, home, dest)
        return y

    @staticmethod
    def backward(
        ctx: _ProjectionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        from ...quack import gemm

        cu, qt, st, vx, vs, home, dest = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        if not grad.size(0):
            dx = grad.new_empty((0, ctx.weight_shape[2])) if need_dx else None
            dw = (
                grad.new_zeros(ctx.weight_shape, dtype=ctx.weight_dtype)
                if need_dw
                else None
            )
            return dx, dw, None, None, None
        with torch.cuda.device(grad.device):
            qy, sy, vy, ys = _activation_parts(grad, cu, need_dx, need_dw, ctx.grad_rng)
            # Regather consumes the same peer buffer as the upcoming dX.
            # Finish its input cast before the GEMM publishes the return.
            if need_dw and ctx.regather is not None:
                assert vx is not None and vs is not None
                x = ctx.regather(vx, vs)
                _, _, vx, vs = _activation_parts(x, cu, False, True)
                del x
            dx = dw = None
            if need_dx:
                if home is not None:
                    qt, st, _, _ = _weight_parts(home.mT, False, ctx.replicas)
                assert qy is not None and sy is not None
                assert qt is not None and st is not None
                dx = gemm(
                    _operand(qy, sy, -1),
                    _operand(qt.mT, st, -2),
                    out=ctx.plan.return_rows(grad.size(0), ctx.weight_shape[2])
                    if ctx.plan is not None
                    else None,
                    cu_seqlens_m=cu,
                    tuned=False,
                )
                del qt, st, qy, sy
            if need_dw:
                assert vy is not None and ys is not None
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
                if ctx.replicas is not None:
                    dw = ctx.replicas.pool.reduce(dw, ctx.replicas.ids)
            if dx is not None and dest is not None:
                from ..peer.nvlink import sum_peer_rows

                assert ctx.plan is not None
                ctx.plan.synchronize()
                dx = sum_peer_rows(ctx.plan.pointers, dest, ctx.weight_shape[2])
        return dx, dw, None, None, None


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
        self.peer: PeerPlan | None = None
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
        # Keep the master as an explicit autograd input. Only the metadata
        # needed for backward survives this call.
        return _Projection.apply(x, self.master, cu, waves, self)
