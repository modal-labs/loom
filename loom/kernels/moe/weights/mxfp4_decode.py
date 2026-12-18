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
        from .mxfp4_decode_cuda import decode_cuda

        return decode_cuda(blocks.contiguous(), scales.contiguous())
    table = torch.tensor(_FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    nibbles = torch.stack((blocks & 15, blocks >> 4), dim=-1).long()
    values = table[nibbles]
    return torch.ldexp(values, (scales.int() - 127)[..., None, None]).reshape(
        experts, outputs, groups * 32
    )
