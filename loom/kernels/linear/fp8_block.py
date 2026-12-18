"""E4M3 projections with one checkpoint multiplier per 128×128 block."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...hardware import require_training_gpu, training_gpu_family
from ...numerics import DType
from ..autograd import Function, FunctionCtx


@triton.jit
def _dequantize_fp8_block(
    Values: tl.tensor,
    Scales: tl.tensor,
    Out: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    E8M0: tl.constexpr,
) -> None:
    # A program spans part of one checkpoint block, sharing a single scale load.
    pid = tl.program_id(0)
    nk: tl.constexpr = tl.cdiv(K, 128)
    nn: tl.constexpr = tl.cdiv(N, ROWS)
    expert = (pid // (nn * nk)).to(tl.int64)
    tile_n, tile_k = (pid // nk) % nn, pid % nk
    scale_row = expert * tl.cdiv(N, 128) + tile_n // (128 // ROWS)
    scale = tl.load(Scales + scale_row * nk + tile_k)
    if E8M0:
        # Code 0 represents 2**-127, a subnormal FP32. Code 255 is NaN.
        code = scale.to(tl.int32)
        bits = tl.where(code == 0, 0x00400000, code << 23)
        scale = tl.where(code == 255, float("nan"), bits.to(tl.float32, bitcast=True))
    row = tile_n * ROWS + tl.arange(0, ROWS)
    col = tile_k * 128 + tl.arange(0, 128)
    valid = (row[:, None] < N) & (col[None, :] < K)
    row = expert * N + row[:, None]
    q = tl.load(Values + row * K + col[None, :], valid).to(tl.float32)
    tl.store(Out + row * OUT_STRIDE + col[None, :], (q * scale).to(tl.bfloat16), valid)


def decode_fp8_block(values: Tensor, scales: Tensor, out: Tensor) -> None:
    """Decode a matrix or expert bank into BF16, including interleaved rows."""
    n, k = values.shape[-2:]
    rows = 16
    grid = (values.numel() // (n * k) * triton.cdiv(n, rows) * triton.cdiv(k, 128),)
    e8m0 = scales.dtype == torch.float8_e8m0fnu
    with torch.cuda.device(values.device):
        _dequantize_fp8_block[grid](
            values,
            scales.view(torch.uint8) if e8m0 else scales,
            out,
            n,
            k,
            out.stride(-2),
            rows,
            e8m0,
        )


@triton.jit
def _quantize_fp8_rows(
    X: tl.tensor,
    Q: tl.tensor,
    Scale: tl.tensor,
    m: tl.tensor,
    padded_m: tl.tensor,
    K_GROUPS: tl.constexpr,
    GROUPS: tl.constexpr,
) -> None:
    # Each group covers 128 consecutive channels of a single token.
    group = tl.program_id(0).to(tl.int64) * GROUPS + tl.arange(0, GROUPS)
    offsets = group[:, None] * 128 + tl.arange(0, 128)[None, :]
    row, block = group // K_GROUPS, group % K_GROUPS
    x = tl.load(X + offsets, row[:, None] < m, 0).to(tl.float32)
    amax = tl.max(tl.abs(x), 1)
    scale = tl.where(amax == 0, 1.0, amax / 448.0)
    tl.store(Q + offsets, x / scale[:, None], row[:, None] < padded_m)
    tl.store(Scale + block * padded_m + row, scale, row < padded_m)


def fp8_block_compute(device: torch.device) -> DType:
    """PyTorch supports FP32 block scales for FP8 GEMMs on Hopper."""
    return DType.FP8_BLOCK if training_gpu_family(device) == "hopper" else DType.BF16


def _bf16_weight(values: Tensor, scales: Tensor) -> Tensor:
    weight = torch.empty_like(values, dtype=torch.bfloat16)
    decode_fp8_block(values, scales, weight)
    return weight


def _hopper_mm(x: Tensor, w: Tensor, sw: Tensor) -> Tensor:
    n, k = w.shape
    m = x.numel() // k
    padded_m = m + (-m) % 4
    q = torch.empty((padded_m, k), device=x.device, dtype=w.dtype)
    sx = torch.empty((k // 128, padded_m), device=x.device, dtype=torch.float32)
    _quantize_fp8_rows[(triton.cdiv(sx.numel(), 16),)](
        x.contiguous(), q, sx, m, padded_m, k // 128, 16
    )
    # cuBLAS on Hopper needs both scale strides aligned to 16 bytes.
    if sw.size(1) % 4:
        sw = F.pad(sw, (0, -sw.size(1) % 4))
    y = F.scaled_mm(
        q,
        w.T,
        sx.T,
        F.ScalingType.BlockWise1x128,
        sw.T,
        F.ScalingType.BlockWise128x128,
        output_dtype=torch.bfloat16,
    )
    # LoRA accumulates in place, so return the fresh output rather than a view.
    return y.resize_((*x.shape[:-1], n))


class FP8BlockMatmul(Function):
    """Keep the frozen base packed between projections, including across backward."""

    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor], x: Tensor, values: Tensor, scales: Tensor
    ) -> Tensor:
        n, k = values.shape
        if (
            not x.is_cuda
            or x.device != values.device
            or x.dtype != torch.bfloat16
            or x.size(-1) != k
        ):
            raise ValueError("FP8 linear requires a matching CUDA BF16 input")
        if not values.is_contiguous() or not scales.is_contiguous():
            raise ValueError("FP8 linear requires contiguous weight blocks and scales")
        ctx.save_for_backward(values, scales)
        require_training_gpu(x.device)
        if not x.numel():
            return x.new_empty((*x.shape[:-1], n))
        if fp8_block_compute(x.device) == DType.FP8_BLOCK:
            with torch.cuda.device(x.device):
                return _hopper_mm(x, values, scales)
        return F.linear(x, _bf16_weight(values, scales))

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor], dy: Tensor
    ) -> tuple[Tensor, None, None]:
        # No gradient quantization. Materialize just this projection's weight
        # for dX and let the GEMM release the scratch space immediately.
        values, scales = ctx.saved_tensors
        return dy @ _bf16_weight(values, scales), None, None
