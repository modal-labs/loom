"""Single-pass BF16 expansion used by the packed-weight reference backend."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _decode_kernel(
    blocks: tl.tensor,
    scales: tl.tensor,
    out: tl.tensor,
    size: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    byte = tl.load(blocks + i // 2, i < size, 0)
    nibble = (byte >> ((i % 2) * 4)) & 15
    magnitude = nibble & 7
    frac = (magnitude & 1).to(tl.float32) * 0.5
    value = tl.where(
        magnitude < 2,
        frac,
        (1.0 + frac) * tl.exp2(((magnitude >> 1) - 1).to(tl.float32)),
    )
    exponent = tl.load(scales + i // 32, i < size, 127).to(tl.int32) - 127
    value = tl.where(nibble >= 8, -value, value) * tl.exp2(exponent.to(tl.float32))
    tl.store(out + i, value, mask=i < size)


def decode_cuda(blocks: Tensor, scales: Tensor) -> Tensor:
    experts, outputs, groups, _ = blocks.shape
    result = torch.empty(
        (experts, outputs, groups * 32), dtype=torch.bfloat16, device=blocks.device
    )
    size = result.numel()
    _decode_kernel[(triton.cdiv(size, 512),)](blocks, scales, result, size, BLOCK=512)
    return result
