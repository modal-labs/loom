"""Frozen expert projections with rowwise block scales."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from loom.block_scaled_tensor import packed_shape
from loom.numerics import DType


@dataclass(frozen=True)
class PackedWeight:
    """One [expert, output, input] projection in its original storage layout."""

    format: DType
    values: Tensor
    block_scales: Tensor
    expert_scales: Tensor | None = None
    shape: tuple[int, int, int] = field(init=False)

    def __post_init__(self) -> None:
        fmt = DType(self.format)
        object.__setattr__(self, "format", fmt)
        if fmt not in (DType.MXFP4, DType.NVFP4, DType.MXFP8):
            raise ValueError("expected mxfp4, nvfp4 or mxfp8")
        shape = packed_shape(fmt, self.values, self.block_scales, self.expert_scales)
        if len(shape) != 3:
            raise ValueError("expected an [expert, output, input] projection")
        if fmt == DType.NVFP4 and self.expert_scales is None:
            raise ValueError("nvfp4 requires one FP32 outer scale per expert")
        if any(t.device != self.device or t.requires_grad for t in self.parts):
            raise ValueError("packed tensors must be frozen and on one device")
        # MXFP4 logical rows can be views into a K-padded native operand.
        if fmt != DType.MXFP4 and (
            not all(shape) or any(not t.is_contiguous() for t in self.parts)
        ):
            raise ValueError("expected nonempty contiguous packed tensors")
        object.__setattr__(self, "shape", shape)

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
        return sum(t.nbytes for t in self.parts)

    def dequantize(self) -> Tensor:
        """Materialize one contiguous BF16 projection for forward or input gradients."""
        out = torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        if not out.numel():
            return out
        if self.device.type == "cuda":
            from .packed_cuda import decode_into

            decode_into(self, out)
            return out

        # Bound temporaries on full-size banks. In E2M1 the low nibble comes first.
        e, n, k = self.shape
        row_step = max(1, (1 << 21) // k)
        lookup = None
        if self.format != DType.MXFP8:
            levels = torch.tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=self.device, dtype=torch.float32
            )
            lookup = torch.cat((levels, -levels))
        for expert in range(e):
            for start in range(0, n, row_step):
                rows = slice(start, start + row_step)
                v = self.values[expert, rows]
                s = self.block_scales[expert, rows].unsqueeze(-1)
                if lookup is not None:
                    codes = torch.stack((v & 15, v >> 4), dim=-1)
                    values = lookup[codes.long()]
                else:
                    values = v.float()
                values = values.reshape(len(v), s.size(1), -1)
                if self.expert_scales is not None:
                    decoded = (values * s.float()) * self.expert_scales[expert]
                else:
                    decoded = torch.ldexp(values, s.int() - 127)
                    # MXFP8 reserves 255 for NaN. MXFP4 uses the raw exponent.
                    if self.format == DType.MXFP8:
                        decoded = decoded.masked_fill(s == 255, float("nan"))
                out[expert, rows] = decoded.reshape(-1, k)
        return out
