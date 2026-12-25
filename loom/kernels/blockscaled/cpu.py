"""Chunked CPU reference for dense and packed block-scaled conversions."""

from __future__ import annotations

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.numerics import DType

from ..rounding import RoundingDraws


def _read(src: Tensor, start: int, stop: int, transpose: bool) -> Tensor:
    """Read a band of output rows, decoding only the overlapping source blocks."""
    if not isinstance(src, BlockScaledTensor):
        return (src.mT if transpose else src)[start:stop].float()

    h, w = src.block_shape
    if transpose:
        # One column of the physical storage holds a group, a pair or one value.
        width = (
            32 if src.format == DType.MXFP4 else 2 if src.format == DType.NVFP4 else 1
        )
        q = src.blocks[:, start // width : stop // width]
        scale = src.scales[:, start // w : stop // w]
    else:
        q = src.blocks[start:stop]
        scale = src.scales[start // h : stop // h]
    if q.dtype == torch.uint8:
        levels = q.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
        codes = torch.stack((q & 15, q >> 4), dim=-1)
        x = torch.cat((levels, -levels))[codes.long()]
    else:
        x = q.float()
    m, n = scale.shape
    x = x.reshape(m, h, n, w)
    scale = scale[:, None, :, None]
    if scale.dtype == torch.uint8:
        x = torch.ldexp(x, scale.int() - 127)
        if src.format == DType.MXFP8:
            x.masked_fill_(scale == 255, float("nan"))
    else:
        x = x * scale.float()
        if src.expert_scales is not None:
            x = x * src.expert_scales
    x = x.reshape(m * h, n * w)
    return x.mT if transpose else x


def _encode(
    x: Tensor,
    dst: BlockScaledTensor,
    start: int,
    inverse: Tensor | None,
    draws: Tensor | None,
) -> None:
    h, w = dst.block_shape
    rows, cols = x.shape
    blocks = x.reshape(rows // h, h, cols // w, w)
    peak = blocks.abs().amax((1, 3), keepdim=True)
    if dst.format == DType.NVFP4:
        assert inverse is not None and dst.expert_scales is not None
        scale = (peak / 6 * inverse).clamp_max(448).to(torch.float8_e4m3fn)
        divisor = scale.float() * dst.expert_scales
        z = torch.where(
            divisor > 0,
            blocks / divisor,
            torch.copysign(torch.zeros_like(blocks), blocks),
        )
    elif dst.format == DType.FP8_BLOCK:
        scale = torch.where(peak == 0, 1.0, peak / 448)
        z = blocks / scale
    else:
        mantissa, exponent = torch.frexp(peak)
        if dst.format == DType.MXFP4:
            power = exponent - 3
        else:
            # RNE maps 464 to 448. SR needs both neighbors to be finite.
            limit = 448 if draws is not None else 464
            power = exponent - 9 + (mantissa > limit / 512)
        power = torch.where(peak == 0, -127, power.clamp(-127, 127))
        scale = (power + 127).to(torch.uint8)
        z = torch.ldexp(blocks, -power)
    dst.scales[start // h : (start + rows) // h].copy_(scale[:, 0, :, 0])

    out = dst.blocks[start : start + rows]
    fp4 = out.dtype == torch.uint8
    z = z.reshape(rows, cols)
    if draws is not None:
        # E2M1 and E4M3 have fixed spacing throughout their subnormal ranges.
        precision, minimum = (2, -1) if fp4 else (4, -9)
        _, exponent = torch.frexp(z.abs())
        unit = torch.exp2((exponent - precision).clamp_min(minimum).float())
        mag = z.abs() / unit
        lower = mag.floor()
        z = torch.copysign((lower + (mag - lower > draws)) * unit, z)
    if fp4:
        edges = z.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
        mag = z.abs().contiguous()
        code = torch.bucketize(mag, edges, out_int32=True)
        # At a midpoint bucketize picks the lower code. Round ties to even.
        code += (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
        code = code.byte() | (z.signbit().byte() << 3)
        out.copy_((code[:, ::2] | (code[:, 1::2] << 4)).reshape_as(out))
    else:
        out.copy_(z.clamp(-448, 448))


def convert(
    src: Tensor, dst: Tensor, transpose: bool, rounding: RoundingDraws | None
) -> None:
    rows, cols = dst.shape[-2:]
    # Every supported block dimension divides 128, including after transposition.
    step = 128 * max(1, (1 << 20) // (128 * cols))
    for i in range(dst.size(0) if dst.ndim == 3 else 1):
        source = src[i] if src.ndim == 3 else src
        target = dst[i] if dst.ndim == 3 else dst
        inverse = None
        if isinstance(target, BlockScaledTensor) and target.format == DType.NVFP4:
            # A first pass obtains the shared scale without expanding the entire matrix.
            assert target.expert_scales is not None
            peak = torch.zeros((), dtype=torch.float32, device=src.device)
            for start in range(0, rows, step):
                x = _read(source, start, start + step, transpose)
                peak = torch.maximum(peak, x.abs().amax())
            target.expert_scales.copy_(peak / (448 * 6))
            inverse = torch.where(peak > 0, torch.full_like(peak, 448 * 6) / peak, 0)
        for start in range(0, rows, step):
            x = _read(source, start, start + step, transpose)
            if isinstance(target, BlockScaledTensor):
                draws = None
                if rounding is not None:
                    draws = rounding.uniform(x.shape, offset=(i * rows + start) * cols)
                _encode(x, target, start, inverse, draws)
            else:
                target[start : start + step].copy_(x)
