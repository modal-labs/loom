from __future__ import annotations

import torch

from loom.numerics import DType

from .packed import PackedWeight


@torch.no_grad()
def quantize(weight: torch.Tensor, format: str | DType) -> PackedWeight:
    """Encode fixture weights with round-to-nearest-even."""
    fmt = DType(format)
    if fmt not in (DType.NVFP4, DType.MXFP8):
        raise ValueError("expected nvfp4 or mxfp8")
    if weight.ndim != 3 or not weight.is_floating_point() or min(weight.shape) < 1:
        raise ValueError("expected nonempty floating [expert, output, input] weights")
    e, n, k = weight.shape
    nvfp4 = fmt == DType.NVFP4
    width = 16 if nvfp4 else 32
    if k % width:
        raise ValueError(f"input width must be a multiple of {width}")
    maxima = torch.maximum(weight.amax((1, 2)).abs(), weight.amin((1, 2)).abs()).float()
    if not torch.isfinite(maxima).all():
        raise ValueError("expert weights must be finite")
    values = torch.empty(
        (e, n, k // 2 if nvfp4 else k),
        device=weight.device,
        dtype=torch.uint8 if nvfp4 else torch.float8_e4m3fn,
    )
    scales = torch.empty(
        (e, n, k // width),
        device=weight.device,
        dtype=torch.float8_e4m3fn if nvfp4 else torch.uint8,
    )
    # 448 is the E4M3 scale maximum and 6 the E2M1 value maximum.
    outer = maxima / (448 * 6) if nvfp4 else None
    edges = (
        weight.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=torch.float32)
        if nvfp4
        else None
    )
    row_step = max(1, (1 << 21) // k)
    for expert in range(e):
        for start in range(0, n, row_step):
            rows = slice(start, start + row_step)
            blocks = weight[expert, rows].float().reshape(-1, k // width, width)
            block_max = blocks.abs().amax(dim=-1)
            if nvfp4:
                assert outer is not None and edges is not None
                inverse = torch.where(maxima[expert] > 0, (448 * 6) / maxima[expert], 0)
                scale = (block_max / 6 * inverse).clamp(max=448).to(torch.float8_e4m3fn)
                divisor = (scale.float() * outer[expert]).unsqueeze(-1)
                z = torch.where(
                    divisor > 0,
                    blocks / divisor,
                    torch.copysign(torch.zeros_like(blocks), blocks),
                )
                mag = z.abs()
                # bucketize takes the lower code at an exact midpoint. Round ties to even.
                code = torch.bucketize(mag, edges, out_int32=True)
                code += (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
                code = (
                    code.to(torch.uint8) | (z.signbit().to(torch.uint8) << 3)
                ).reshape(-1, k)
                values[expert, rows] = code[:, ::2] | (code[:, 1::2] << 4)
            else:
                # Smallest power of two for which the maximum rounds to finite E4M3.
                mantissa, exponent = torch.frexp(block_max)
                power = (exponent - 9 + (mantissa > (464 / 512))).clamp(-127, 127)
                power = torch.where(block_max == 0, -127, power)
                scale = (power + 127).to(torch.uint8)
                z = torch.ldexp(blocks, -power.unsqueeze(-1)).clamp(-448, 448)
                values[expert, rows] = z.reshape(-1, k).to(torch.float8_e4m3fn)
            scales[expert, rows] = scale
    return PackedWeight(fmt, values, scales, outer)
