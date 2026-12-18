"""Decode MXFP4 checkpoint weights for BF16 computation."""

import torch
from torch import Tensor

# Low nibble is the first coefficient in each byte. Each scale covers 32 coefficients.
_FP4_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def decode_weight(blocks: Tensor, scales: Tensor) -> Tensor:
    """Return one temporary BF16 projection bank in [experts, out, in] order."""
    experts, outputs, groups, packed = blocks.shape
    if packed != 16 or scales.shape != blocks.shape[:-1]:
        raise ValueError("Invalid GPT-OSS MXFP4 block/scale shape")
    if (
        blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or blocks.device != scales.device
    ):
        raise ValueError("MXFP4 blocks and scales must be uint8 tensors on one device")
    if blocks.is_cuda:
        from ..mxfp4_decode import decode_cuda

        return decode_cuda(blocks.contiguous(), scales.contiguous())
    table = torch.tensor(_FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    nibbles = torch.stack((blocks & 15, blocks >> 4), dim=-1).long()
    values = table[nibbles]
    return torch.ldexp(values, (scales.int() - 127)[..., None, None]).reshape(
        experts, outputs, groups * 32
    )


_E2M1_TO_E4M3_BYTES = (
    0x00,
    0x30,
    0x38,
    0x3C,
    0x40,
    0x44,
    0x48,
    0x4C,
    0x80,
    0xB0,
    0xB8,
    0xBC,
    0xC0,
    0xC4,
    0xC8,
    0xCC,
)


def unpack_mxfp4_to_e4m3(blocks: Tensor) -> Tensor:
    """Losslessly expand packed E2M1 nibbles [E, N, K/32, 16] to E4M3 [E, N, K].

    Every E2M1 value is exact in float8_e4m3fn, so the original UE8M0 1x32
    scales apply unchanged for W4A8 forward GEMMs.
    """
    if blocks.ndim != 4 or blocks.size(-1) != 16 or blocks.dtype != torch.uint8:
        raise ValueError("expected uint8 MXFP4 blocks with shape [E, N, K/32, 16]")
    lut = torch.tensor(_E2M1_TO_E4M3_BYTES, dtype=torch.uint8, device=blocks.device)
    flat = blocks.flatten(2)
    lo = lut[(flat & 0x0F).to(torch.int64)]
    hi = lut[(flat >> 4).to(torch.int64)]
    return torch.stack((lo, hi), dim=-1).flatten(-2).view(torch.float8_e4m3fn)
