"""Routed BF16 GEMMs that decode frozen checkpoint-format MXFP4 tiles in registers."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from .triton_utils import next_power_of_2


@triton.jit
def _weight_tile(
    blocks: tl.tensor,
    scales: tl.tensor,
    expert: tl.tensor,
    output_idx: tl.tensor,
    input_idx: tl.tensor,
    OUT: tl.constexpr,
    IN: tl.constexpr,
) -> tl.tensor:
    # Checkpoint layout is [E, OUT, IN//32, 16]. Even input columns use the low nibble.
    row = expert.to(tl.int64) * OUT + output_idx
    valid = (output_idx[:, None] < OUT) & (input_idx[None, :] < IN)
    packed = tl.load(
        blocks + row[:, None] * (IN // 2) + input_idx[None, :] // 2, valid, 0
    )
    code = (packed.to(tl.int32) >> ((input_idx[None, :] % 2) * 4)) & 15
    exponent = tl.load(
        scales + row[:, None] * (IN // 32) + input_idx[None, :] // 32, valid, 127
    )
    # Form the BF16 encoding directly. The nonzero E2M1 levels are
    # 0.5, 1, 1.5, 2, 3, 4 and 6, so only one BF16 fraction bit is needed.
    mag = code & 7
    exp = exponent.to(tl.int32) + (mag >> 1) - 1
    frac = tl.where((mag >= 3) & ((mag & 1) == 1), 64, 0)
    bits = tl.where(exp > 0, (exp << 7) | frac, (128 + frac) >> tl.maximum(1 - exp, 0))
    bits = tl.where(exp >= 255, 0x7F80, bits)
    bits = tl.where(mag == 0, 0, bits)
    # Match the reference BF16 ldexp behavior for the reserved E8M0 code.
    bits = tl.where(exponent == 255, tl.where(mag == 0, 0x7FC0, 0x7F80), bits)
    return (bits | ((code & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _project(
    X: tl.tensor,
    BLOCKS: tl.tensor,
    SCALES: tl.tensor,
    BIAS: tl.tensor,
    ENDS: tl.tensor,
    TILE_ENDS: tl.tensor,
    Y: tl.tensor,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXPERT_TILE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    experts = tl.arange(0, EXPERT_TILE)
    ends = tl.load(TILE_ENDS + experts, experts < EXPERTS, other=2147483647)
    expert = tl.sum((tile >= ends).to(tl.int32), axis=0)
    if expert == EXPERTS:
        return
    tile_start = tl.load(TILE_ENDS + expert - 1, expert > 0, other=0)
    row_start = tl.load(ENDS + expert - 1, expert > 0, other=0)
    row_end = tl.load(ENDS + expert)
    m = (row_start + (tile - tile_start) * BM + tl.arange(0, BM)).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    output_width: tl.constexpr = IN if TRANSPOSE else OUT
    inner: tl.constexpr = OUT if TRANSPOSE else IN
    acc = tl.full((BM, BN), 0, tl.float32)
    for t in range(tl.cdiv(inner, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(
            X + m[:, None] * inner + k[None, :],
            (m[:, None] < row_end) & (k[None, :] < inner),
            0,
        )
        if TRANSPOSE:
            w = _weight_tile(BLOCKS, SCALES, expert, k, n, OUT, IN)
            acc = tl.dot(x, w, acc)
        else:
            w = _weight_tile(BLOCKS, SCALES, expert, n, k, OUT, IN)
            acc = tl.dot(x, tl.trans(w), acc)
    result = acc.to(tl.bfloat16)
    if not TRANSPOSE:
        bias = tl.load(BIAS + expert * OUT + n, n < OUT, other=0)
        result = (result.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + m[:, None] * output_width + n[None, :],
        result,
        (m[:, None] < row_end) & (n[None, :] < output_width),
    )


def _launch(
    x: Tensor,
    ends: Tensor,
    counts: Tensor,
    blocks: Tensor,
    scales: Tensor,
    bias: Tensor | None,
    transpose: bool,
) -> Tensor:
    experts, out_features, groups, _ = blocks.shape
    in_features = groups * 32
    width = in_features if transpose else out_features
    result = x.new_empty((x.shape[0], width))
    # Measured with the GPT-OSS-20B projection shapes and 4K/32K rows of top-4 input.
    bm, bn, warps = 32, 64, 4
    if (in_features, out_features) in (
        (2880, 5760),
        (2880, 2880),
    ) and torch.cuda.get_device_capability(x.device) == (10, 3):
        bm, bn, warps = (64, 128, 4) if transpose else (128, 128, 8)
    tile_ends = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    row_tiles = triton.cdiv(x.shape[0], bm) + experts - 1
    if x.shape[0]:
        _project[(row_tiles, triton.cdiv(width, bn))](
            x.contiguous(),
            blocks,
            scales,
            bias,
            ends,
            tile_ends,
            result,
            in_features,
            out_features,
            experts,
            next_power_of_2(experts),
            transpose,
            bm,
            bn,
            64,
            num_warps=warps,
            num_stages=2,
        )
    return result


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: Tensor,
        ends: Tensor,
        blocks: Tensor,
        scales: Tensor,
        bias: Tensor | None,
    ) -> Tensor:
        counts = ends - torch.nn.functional.pad(ends[:-1], (1, 0))
        ctx.save_for_backward(ends, counts, blocks, scales)
        return _launch(x, ends, counts, blocks, scales, bias, False)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, None, None, None, None]:
        ends, counts, blocks, scales = ctx.saved_tensors
        # The transposed kernel reads the same packed bytes and skips bias.
        dx = _launch(grad, ends, counts, blocks, scales, None, True)
        return dx, None, None, None, None


def grouped_projection(
    rows: Tensor, ends: Tensor, blocks: Tensor, scales: Tensor, bias: Tensor | None
) -> Tensor:
    """Project expert-sorted rows using cumulative row ends (empty experts may repeat)."""
    if (
        rows.ndim != 2
        or blocks.ndim != 4
        or blocks.shape[-1] != 16
        or rows.shape[1] != blocks.shape[2] * 32
        or scales.shape != blocks.shape[:-1]
        or bias.shape != blocks.shape[:2]
        or ends.shape != (blocks.shape[0],)
    ):
        raise ValueError("invalid MXFP4 grouped projection shapes")
    if (
        rows.dtype != torch.bfloat16
        or bias.dtype != torch.bfloat16
        or bias.requires_grad
    ):
        raise ValueError(
            "MXFP4 grouped projection requires BF16 rows and a frozen BF16 bias"
        )
    if (
        blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or ends.dtype != torch.int32
    ):
        raise ValueError("expected uint8 MXFP4 blocks/scales and int32 expert ends")
    if not rows.is_cuda or any(
        t.device != rows.device or not t.is_contiguous()
        for t in (blocks, scales, bias, ends)
    ):
        raise ValueError(
            "MXFP4 grouped weights and offsets must be contiguous on the rows' CUDA device"
        )
    return _FrozenProjection.apply(rows, ends, blocks, scales, bias)
