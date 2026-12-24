"""Frozen Inkling-2 expert weights in the published NVFP4 and MXFP8 layouts.

Rows are preserved, including the interleaved gate/up rows of checkpoint w13.
The GEMM fallback expands one bank to BF16. Activations remain BF16.
"""

from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor

from loom.numerics import DType


@dataclass(frozen=True)
class InklingPackedWeight:
    """One [expert, output, input] projection with rowwise block scales."""

    format: DType
    values: torch.Tensor
    block_scales: torch.Tensor
    expert_scales: torch.Tensor | None = None

    def __post_init__(self) -> None:
        fmt = DType(self.format)
        object.__setattr__(self, "format", fmt)
        if fmt not in (DType.NVFP4, DType.MXFP8):
            raise ValueError("Inkling expert format must be nvfp4 or mxfp8")
        if self.values.ndim != 3 or min(self.values.shape) < 1:
            raise ValueError(
                "values must have nonempty [expert, output, packed input] shape"
            )
        e, n, k = self.shape
        nvfp4 = fmt == DType.NVFP4
        block_width = 16 if nvfp4 else 32
        value_dtype = torch.uint8 if nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if nvfp4 else torch.uint8
        if k % block_width or self.block_scales.shape != (e, n, k // block_width):
            raise ValueError(
                f"expected one block scale per row and {block_width} input columns"
            )
        if self.values.dtype != value_dtype or self.block_scales.dtype != scale_dtype:
            raise ValueError(
                f"{fmt} requires {value_dtype} values and {scale_dtype} block scales"
            )
        tensors = [self.values, self.block_scales]
        if nvfp4:
            s = self.expert_scales
            if s is None or s.shape != (e,) or s.dtype != torch.float32:
                raise ValueError("nvfp4 requires one FP32 outer scale per expert")
            tensors.append(s)
        elif self.expert_scales is not None:
            raise ValueError("mxfp8 uses block scales only")
        if any(
            t.device != self.device or not t.is_contiguous() or t.requires_grad
            for t in tensors
        ):
            raise ValueError(
                "packed tensors must be frozen, contiguous and on one device"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        e, n, k = self.values.shape
        return e, n, k * 2 if self.format == DType.NVFP4 else k

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def parts(self) -> list[Tensor]:
        parts = [self.values, self.block_scales]
        if self.expert_scales is not None:
            parts.append(self.expert_scales)
        return parts

    @property
    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.parts)

    @classmethod
    def from_checkpoint(
        cls,
        format: str | DType,
        values: Tensor,
        block_scales: Tensor,
        *,
        amax: Tensor | None = None,
        outer_scale_denominator: Tensor | None = None,
    ) -> Self:
        """Use the release's _weight, _weight_scale and optional NVFP4 sidecars."""
        fmt = DType(format)
        if fmt == DType.NVFP4:
            if (
                amax is None
                or outer_scale_denominator is None
                or values.ndim != 3
                or amax.shape != (values.size(0),)
                or outer_scale_denominator.shape != (1,)
                or amax.dtype != torch.float32
                or outer_scale_denominator.dtype != torch.float32
                or amax.device != values.device
                or outer_scale_denominator.device != values.device
            ):
                raise ValueError(
                    "nvfp4 requires checkpoint FP32 expert amax and tensor denominator"
                )
            if not (
                torch.isfinite(outer_scale_denominator) & (outer_scale_denominator > 0)
            ).all():
                raise ValueError("nvfp4 denominator must be finite and positive")
            if not (torch.isfinite(amax) & (amax >= 0)).all():
                raise ValueError("nvfp4 amax must be finite and nonnegative")
            return cls(fmt, values, block_scales, amax / outer_scale_denominator)
        if amax is not None or outer_scale_denominator is not None:
            raise ValueError("mxfp8 has no amax or outer-scale denominator")
        return cls(fmt, values, block_scales)

    @classmethod
    @torch.no_grad()
    def quantize(cls, weight: torch.Tensor, format: str | DType) -> Self:
        """Encode frozen test or random weights with the release's nearest rounding."""
        fmt = DType(format)
        if fmt not in (DType.NVFP4, DType.MXFP8):
            raise ValueError("Inkling expert format must be nvfp4 or mxfp8")
        if weight.ndim != 3 or not weight.is_floating_point() or min(weight.shape) < 1:
            raise ValueError(
                "expected nonempty floating [expert, output, input] weights"
            )
        e, n, k = weight.shape
        nvfp4 = fmt == DType.NVFP4
        width = 16 if nvfp4 else 32
        if k % width:
            raise ValueError(f"input width must be a multiple of {width}")
        maxima = torch.maximum(
            weight.amax((1, 2)).abs(), weight.amin((1, 2)).abs()
        ).float()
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
            weight.new_tensor(
                [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=torch.float32
            )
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
                    inverse = torch.where(
                        maxima[expert] > 0, (448 * 6) / maxima[expert], 0
                    )
                    scale = (
                        (block_max / 6 * inverse).clamp(max=448).to(torch.float8_e4m3fn)
                    )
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
        return cls(fmt, values, scales, outer)

    def dequantize(self) -> torch.Tensor:
        """Materialize one contiguous BF16 projection for forward or input gradients."""
        out = torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        if self.device.type == "cuda":
            from .inkling_dequant_cuda import decode_into

            decode_into(self, out)
            return out

        # CPU reference processes rows in chunks to bound temporaries on full-size banks.
        e, n, k = self.shape
        row_step = max(1, (1 << 21) // k)
        if self.expert_scales is not None:
            levels = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=self.device
            )
            lookup = torch.cat((levels, -levels))
        for expert in range(e):
            for start in range(0, n, row_step):
                rows = slice(start, start + row_step)
                v = self.values[expert, rows]
                s = self.block_scales[expert, rows].unsqueeze(-1)
                if self.expert_scales is not None:
                    codes = torch.stack([v & 15, v >> 4], dim=-1).reshape(
                        -1, k // 16, 16
                    )
                    decoded = (
                        lookup[codes.long()] * s.float() * self.expert_scales[expert]
                    )
                else:
                    decoded = torch.ldexp(
                        v.float().reshape(-1, k // 32, 32), s.int() - 127
                    )
                    decoded = decoded.masked_fill(s == 255, float("nan"))
                out[expert, rows] = decoded.reshape(-1, k)
        return out
