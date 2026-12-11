"""Reference MXFP4 decode, grouped projection and input gradient."""

import torch
from torch.nn import functional as F


# Low nibble is the first coefficient in each byte. Each scale covers 32 coefficients.
_FP4_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def decode_weight(blocks, scales):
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
        from .mxfp4_decode import decode_cuda

        return decode_cuda(blocks.contiguous(), scales.contiguous())
    table = torch.tensor(_FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    nibbles = torch.stack((blocks & 15, blocks >> 4), dim=-1).long()
    values = table[nibbles]
    return torch.ldexp(values, (scales.int() - 127)[..., None, None]).reshape(
        experts, outputs, groups * 32
    )


def _grouped_mm(rows, weights, offsets):
    if rows.is_cuda:
        if not hasattr(F, "grouped_mm"):
            raise RuntimeError(
                "The packed GPT-OSS reference on CUDA requires torch.nn.functional.grouped_mm (available in the pinned Modal image)"
            )
        return F.grouped_mm(rows, weights, offs=offsets)
    # Small CPU reference and loader checks also work on Torch releases without
    # a native grouped GEMM on CPU. Empty experts have empty row groups.
    groups = torch.tensor_split(rows, offsets[:-1].tolist())
    return torch.cat([x @ w for x, w in zip(groups, weights, strict=True)])


class _PackedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, offsets, blocks, scales):
        ctx.save_for_backward(offsets, blocks, scales)
        return _grouped_mm(rows, decode_weight(blocks, scales).transpose(1, 2), offsets)

    @staticmethod
    def backward(ctx, grad):
        offsets, blocks, scales = ctx.saved_tensors
        # Save only the packed bank. Decode it again for the transposed input adjoint.
        return (
            _grouped_mm(grad.contiguous(), decode_weight(blocks, scales), offsets),
            None,
            None,
            None,
        )


def reference_projection(rows, offsets, blocks, scales):
    """Grouped BF16 forward and input adjoint with a transient decoded projection."""
    return _PackedProjection.apply(rows, offsets, blocks, scales)
