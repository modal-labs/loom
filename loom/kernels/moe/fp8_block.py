"""Frozen E4M3 expert weights with an FP32 or E8M0 scale per 128x128 block."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Self

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...hardware import training_gpu_family
from ...numerics import DType

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..rounding_rng import SeedGenerator
    from .blockscaled import NativeMXFP8Weight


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


def _operand(values: Tensor, scales: Tensor) -> BlockScaledOperand:
    from quack.blockscaled.operand import BlockScaledOperand

    # One 128x128 block is exactly one CUTLASS scale tile. All 128 rows
    # and their four 32-column scale groups share the checkpoint exponent.
    packed = scales.view(torch.uint8)[..., None, None, None].expand(
        -1, -1, -1, 32, 4, 4
    )
    return BlockScaledOperand.from_parts(
        values.contiguous().mT,
        packed.contiguous().view(torch.float8_e8m0fnu),
        "mxfp8_e4m3",
        quant_dim=-2,
    )


@dataclass(frozen=True)
class FP8BlockWeight:
    """Checkpoint values [E,N,K] and multipliers [E,ceil(N/128),ceil(K/128)]."""

    values: Tensor
    weight_scale_inv: Tensor
    _up: FP8BlockWeight | None = field(default=None, kw_only=True, repr=False)
    format: ClassVar[DType] = DType.FP8_BLOCK

    def __post_init__(self) -> None:
        if (
            self.values.dtype != torch.float8_e4m3fn
            or self.values.ndim != 3
            or min(self.values.shape) < 1
        ):
            raise ValueError("expected nonempty E4M3FN expert weights [E,N,K]")
        e, n, k = self.values.shape
        if self.weight_scale_inv.dtype not in (
            torch.float32,
            torch.float8_e8m0fnu,
        ) or self.weight_scale_inv.shape != (e, (n + 127) // 128, (k + 127) // 128):
            raise ValueError(
                "expected one FP32 or E8M0 weight_scale_inv per 128x128 block"
            )
        if any(
            t.device != self.device or t.requires_grad or not t.is_contiguous()
            for t in (self.values, self.weight_scale_inv)
        ):
            raise ValueError(
                "expert tensors must be frozen, contiguous and on one device"
            )

        if self._up is not None and (
            self._up._up is not None
            or self.values.shape != self._up.shape
            or self.device != self._up.device
        ):
            raise ValueError(
                "expected separate gate and up weights of equal shape on one device"
            )

    @classmethod
    def from_gate_up(cls, gate: FP8BlockWeight, up: FP8BlockWeight) -> Self:
        """Pair two separate checkpoints without copying or mixing their scale grids."""
        if gate._up is not None:
            raise ValueError("gate is already paired with an up projection")
        return cls(gate.values, gate.weight_scale_inv, _up=up)

    @property
    def shape(self) -> tuple[int, int, int]:
        e, n, k = self.values.shape
        return e, n if self._up is None else 2 * n, k

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def storage_bytes(self) -> int:
        size = self.values.nbytes + self.weight_scale_inv.nbytes
        return size if self._up is None else size + self._up.storage_bytes

    def dequantize(self) -> Tensor:
        """Multiply in FP32 using the checkpoint scales and round once to BF16."""
        out = torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        if self._up is None:
            self._decode_into(out)
        else:
            # Write the two projections directly into adjacent gate/up rows.
            self._decode_into(out[:, ::2])
            self._up._decode_into(out[:, 1::2])
        return out

    def _decode_into(self, out: Tensor) -> None:
        e, n, k = self.values.shape
        if self.values.is_cuda:
            rows = 16
            grid = (e * triton.cdiv(n, rows) * triton.cdiv(k, 128),)
            scales = self.weight_scale_inv
            e8m0 = scales.dtype == torch.float8_e8m0fnu
            with torch.cuda.device(self.device):
                _dequantize_fp8_block[grid](
                    self.values,
                    scales.view(torch.uint8) if e8m0 else scales,
                    out,
                    n,
                    k,
                    out.stride(1),
                    rows,
                    e8m0,
                )
        else:
            # Keep the CPU reference's FP32 temporaries bounded on large banks.
            for expert in range(e):
                for start in range(0, n, 128):
                    tile = self.values[expert, start : start + 128]
                    scales = self.weight_scale_inv[expert, start // 128].float()
                    out[expert, start : start + 128] = (
                        tile.float() * scales.repeat_interleave(128)[:k]
                    )

    def as_native(
        self, *, grad_rng: SeedGenerator | None = None
    ) -> NativeMXFP8Weight | None:
        """Prepare both Blackwell operands at load time if all scales are exact E8M0."""
        _, n, k = self.shape
        # Each group of 32 columns in the transposed gate/up would mix two scales.
        if (
            self._up is not None
            or n % 32
            or k % 32
            or training_gpu_family(self.device) != "blackwell"
        ):
            return None
        scales = self.weight_scale_inv
        if scales.dtype == torch.float32:
            scales = scales.to(torch.float8_e8m0fnu)
            if not torch.equal(scales.float(), self.weight_scale_inv):
                return None
        from .blockscaled import NativeMXFP8Weight

        return NativeMXFP8Weight(
            _operand(self.values, scales),
            _operand(self.values.mT, scales.mT),
            grad_rng=grad_rng,
        )
