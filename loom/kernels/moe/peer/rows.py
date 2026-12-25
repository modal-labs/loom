"""Encode each source token once for local and NVLink gate/up gathers."""

from __future__ import annotations

import torch

from loom.numerics import DType

from ...blockscaled.mx_rows import pack_mx_rows
from ...blockscaled.rows import pack_nvfp4_rows
from .nvlink import PeerPlan


def record_layout(k: int, fmt: DType) -> tuple[int, int, int]:
    """Bytes of codes, values per scale, and padded byte stride per source row."""
    alignment = 32 if k < 64 else 128
    codes = k if fmt == DType.MXFP8 else k // 2
    sf_vec = 16 if fmt == DType.NVFP4 else 32
    payload = codes + k // sf_vec + (4 if fmt == DType.NVFP4 else 0)
    return codes, sf_vec, (payload + alignment - 1) // alignment * alignment


def pack_source_rows(
    x: torch.Tensor,
    fmt: DType,
    route: PeerPlan | None = None,
    *,
    mxfp8_training: bool = False,
) -> torch.Tensor:
    """Write local records or publish into the peer buffer's hidden-state region."""
    m, k = x.shape
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not k
        or k % 32
    ):
        raise ValueError("expected contiguous BF16 tokens with width divisible by 32")
    _, _, stride = record_layout(k, fmt)
    if route is None:
        records = x.new_empty((m, stride), dtype=torch.uint8)
    else:
        records = route.buffers[0][0].view(torch.uint8)
        if (
            records.device != x.device
            or m > route.max_rows
            or m * stride > min(records.nbytes, 2 * route.max_rows * k)
        ):
            raise ValueError("insufficient peer storage for packed source tokens")
    if not m:
        return records
    if fmt in (DType.MXFP4, DType.MXFP8):
        fp8 = fmt == DType.MXFP8
        pack_mx_rows(x, records, stride, fp8=fp8, training=fp8 and mxfp8_training)
    elif fmt == DType.NVFP4:
        pack_nvfp4_rows(x, records, stride)
    else:
        raise ValueError(f"unsupported source row format {fmt}")
    return records
