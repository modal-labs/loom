"""Blackwell MXFP8 dense training with 32×32 weights and bidirectional activations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..hardware import training_gpu_family
from ..numerics import DType
from .autograd import Function, FunctionCtx
from .moe.weights.inkling_dequant_cuda import decode_into
from .moe.weights.inkling_quant import InklingPackedWeight
from .moe.weights.mxfp8_training import (
    _codes,
    _operand,
    _power,
    _scale_index,
    _weight_parts,
)
from .rounding import RoundingKey, RoundingStream


@triton.jit
def _cast_dense_mxfp8(
    X: tl.tensor,
    H: tl.tensor,
    SH: tl.tensor,
    V: tl.tensor,
    SV: tl.tensor,
    State: tl.tuple,
    m: tl.tensor,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    C: tl.constexpr,
    CEIL_SCALE: tl.constexpr,
    FLUSH_ZERO_SCALE: tl.constexpr,
) -> None:
    # One load feeds 1×32 blocks for forward/dX and 32×1 blocks for dW.
    # Both code matrices stay row-major. QuACK accepts strided reduction axes.
    mb, cb = tl.program_id(0), tl.program_id(1)
    rows = mb * 32 + tl.arange(0, 32)
    cols = cb * C + tl.arange(0, C)
    offsets = rows[:, None].to(tl.int64) * SX0 + cols[None, :] * SX1
    x = tl.load(X + offsets, rows[:, None] < m, 0).to(tl.float32)
    out = rows[:, None].to(tl.int64) * K + cols[None, :]
    first = (mb.to(tl.int64) * (K // C) + cb) * (32 * C // 16)
    if H is not None:
        groups = cb * (C // 32) + tl.arange(0, C // 32)
        xh = tl.reshape(x, (32, C // 32, 32))
        peak = tl.max(tl.abs(xh), 2)
        ph = _power(peak, CEIL_SCALE or State is not None)
        if FLUSH_ZERO_SCALE:
            # The sampler's swizzled quantizer uses a zero multiplier for E8M0 byte 0.
            xh = tl.where(ph[:, :, None] == -127, xh * 0.0, xh)
        elif CEIL_SCALE:
            ph = tl.where(peak == 0, -127, tl.maximum(ph, -126))
        qh = _codes(xh, ph[:, :, None], State, first)
        tl.store(H + out, tl.reshape(qh, (32, C)))
        tl.store(
            SH + _scale_index(rows[:, None], groups[None, :], tl.cdiv(K, 128)), ph + 127
        )
    if V is not None:
        if H is not None:
            first += tl.num_programs(0).to(tl.int64) * (32 * K // 16)
        pv = _power(tl.max(tl.abs(x), 0), State is not None)
        qv = _codes(x, pv[None, :], State, first)
        tl.store(V + out, qv)
        tl.store(SV + _scale_index(cols, mb, tl.cdiv(m, 128)), pv + 127)


def _cast(
    x: Tensor,
    horizontal: bool,
    vertical: bool,
    key: RoundingKey | None = None,
    *,
    ceil_scale: bool = False,
    flush_zero_scale: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    m, k = x.shape
    padded = triton.cdiv(m, 32) * 32
    state = None
    if key is not None:
        count = padded * k * (horizontal + vertical)
        state = key.draws(count, RoundingStream.LINEAR_DY).kernel_args(count, x.device)

    def buffers(rows: int, cols: int) -> tuple[Tensor, Tensor]:
        q = torch.empty((padded, k), device=x.device, dtype=torch.float8_e4m3fn)
        # A partial scale tile may still be read by the last MMA.
        allocate = torch.zeros if rows % 128 or cols % 128 else torch.empty
        s = allocate(
            (triton.cdiv(rows, 128), triton.cdiv(cols, 128), 32, 4, 4),
            device=x.device,
            dtype=torch.uint8,
        )
        return q, s

    h, sh = buffers(padded, k) if horizontal else (None, None)
    v, sv = buffers(k, padded) if vertical else (None, None)
    tile = 128 if k % 128 == 0 else 32
    _cast_dense_mxfp8[(padded // 32, k // tile)](
        x,
        h,
        sh,
        v,
        sv,
        state,
        m,
        k,
        *x.stride(),
        tile,
        ceil_scale,
        flush_zero_scale,
        num_warps=2 if tile == 128 else 1,
    )
    return h, sh, v, sv


def frozen_mxfp8_mm(
    x: Tensor, values: Tensor, scales: Tensor, shards: int = 0
) -> Tensor:
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    from .quack import gemm

    n, k = values.shape
    if x.dtype != torch.bfloat16 or x.size(-1) != k or x.device != values.device:
        raise ValueError("MXFP8 linear requires matching BF16 input")
    if shards and (x.ndim != 2 or k % (128 * shards)):
        raise ValueError("Sampler shards need 2-D inputs and whole 128-column tiles")
    if not x.numel():
        return x.new_empty(
            (shards, *x.shape[:-1], n) if shards > 1 else (*x.shape[:-1], n)
        )
    with torch.cuda.device(x.device):
        qx, sx, _, _ = _cast(
            x.reshape(-1, k), True, False, ceil_scale=True, flush_zero_scale=shards > 0
        )
        assert qx is not None and sx is not None
        sw = pack_scale_2d_to_blocked_contig(scales)
        if shards > 1:

            def split(t: Tensor) -> Tensor:
                return t.unflatten(1, (shards, -1)).transpose(0, 1)

            lhs = _operand(split(qx[: x.size(0)]), split(sx), -1)
            rhs = _operand(split(values).mT, split(sw[0]), -2)
            return gemm(lhs, rhs, tuned=False)
        y = gemm(_operand(qx, sx, -1), _operand(values.T, sw, -2), tuned=False)
    return y.resize_((*x.shape[:-1], n))


def frozen_mxfp8_dx(dy: Tensor, values: Tensor, scales: Tensor) -> Tensor:
    packed = InklingPackedWeight(DType.MXFP8, values[None], scales[None])
    weight = dy.new_empty(values.shape)
    decode_into(packed, weight[None])
    return dy @ weight


class FrozenMXFP8Matmul(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor], x: Tensor, values: Tensor, scales: Tensor
    ) -> Tensor:
        ctx.save_for_backward(values, scales)
        return frozen_mxfp8_mm(x, values, scales)

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor], dy: Tensor
    ) -> tuple[Tensor, None, None]:
        values, scales = ctx.saved_tensors
        return frozen_mxfp8_dx(dy, values, scales), None, None


class _LinearCtx(
    FunctionCtx[Tensor | None, Tensor | None, Tensor | None, Tensor | None]
):
    weight_dtype: torch.dtype
    grad_key: RoundingKey | None


class _Linear(Function):
    @staticmethod
    def forward(
        ctx: _LinearCtx, x: Tensor, weight: Tensor, grad_key: RoundingKey | None
    ) -> Tensor:
        from .quack import gemm

        need_dx, need_dw = ctx.needs_input_grad[:2]
        with torch.cuda.device(x.device):
            qw, sw, wt, st = _weight_parts(weight[None], need_dx)
            qx, sx, vx, sv = _cast(x, True, need_dw)
            assert qx is not None and sx is not None
            y = gemm(_operand(qx, sx, -1), _operand(qw[0].T, sw, -2), tuned=False)
        ctx.weight_dtype = weight.dtype
        ctx.grad_key = grad_key
        ctx.save_for_backward(wt, st, vx, sv)
        # Trim the padded rows without returning a view from a custom Function.
        return y.resize_(x.size(0), weight.size(0))

    @staticmethod
    def backward(
        ctx: _LinearCtx, dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        from .quack import gemm

        wt, st, vx, sv = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx = dw = None
        with torch.cuda.device(dy.device):
            qy, sy, vy, ys = _cast(dy, need_dx, need_dw, ctx.grad_key)
            if need_dx:
                assert qy is not None and sy is not None
                assert wt is not None and st is not None
                dx = gemm(_operand(qy, sy, -1), _operand(wt[0].T, st, -2), tuned=False)[
                    : dy.size(0)
                ]
            if need_dw:
                assert vy is not None and ys is not None
                assert vx is not None and sv is not None
                dw = gemm(
                    _operand(vy.T, ys, -1),
                    _operand(vx, sv, -2),
                    out_dtype=ctx.weight_dtype,
                    tuned=False,
                )
        return dx, dw, None


def mxfp8_linear(
    input: Tensor, weight: Tensor, *, grad_key: RoundingKey | None = None
) -> Tensor:
    """Project BF16 rows using a trainable BF16 or FP32 [out, in] weight.

    A rounding key enables independent stochastic rounding of dY for dX and dW.
    Token counts may be ragged. Padded rows contribute zero to dW.
    """
    if (
        weight.ndim != 2
        or input.ndim == 0
        or input.size(-1) != weight.size(1)
        or any(d < 1 or d % 32 for d in weight.shape)
    ):
        raise ValueError("MXFP8 linear needs matching widths divisible by 32")
    if input.dtype != torch.bfloat16 or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MXFP8 linear needs BF16 input and BF16 or FP32 weight")
    if (
        input.device != weight.device
        or training_gpu_family(input.device) != "blackwell"
    ):
        raise ValueError("MXFP8 linear requires a shared Blackwell GPU")
    if not input.numel():
        return torch.nn.functional.linear(input, weight.to(input.dtype))
    if not torch.is_grad_enabled():
        # FunctionCtx.needs_input_grad only checks requires_grad on its inputs.
        input, weight = input.detach(), weight.detach()
    y = _Linear.apply(input.reshape(-1, weight.size(1)), weight, grad_key)
    return y.reshape(*input.shape[:-1], weight.size(0))
