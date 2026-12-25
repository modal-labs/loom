"""Encode each source token once for local and NVLink gate/up gathers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from loom.numerics import DType

from ...activation.gated_mxfp8_backward import _save_preact_mxfp8
from ...blockscaled.rows import pack_nvfp4_rows
from ...mxfp8 import _codes, _power
from ...triton_utils import next_power_of_2
from .nvlink import PeerPlan


@triton.jit
def _pack_mxfp8_rows(
    X: tl.tensor,
    Packed: tl.tensor,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    TRAINING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * TILE
    col = start + tl.arange(0, TILE)
    x = tl.load(X + row * K + col, col < K, 0)
    record = Packed + row * STRIDE
    if TRAINING:
        # Match the grouped training cast even for NaN and infinity.
        values = x.to(tl.float32).reshape(TILE // 32, 32)
        power = _power(tl.max(tl.abs(values), 1))
        codes = _codes(values, power[:, None]).reshape(TILE)
        tl.store(record + col, codes.to(tl.uint8, bitcast=True), col < K)
        group = start // 32 + tl.arange(0, TILE // 32)
        tl.store(record + K + group, (power + 127).to(tl.uint8), group < K // 32)
        return
    even, odd = tl.split(x.reshape(TILE // 2, 2))
    # Saved preactivations use the same RNE E4M3 pairs and one scale per 32.
    _save_preact_mxfp8(record, record + K, even, odd, start // 2, K // 2, TILE // 2)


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
    if fmt == DType.MXFP4:
        from ...blockscaled.mxfp4_rows import encode_mxfp4_rows

        encode_mxfp4_rows(x, records, record_stride=stride)
    elif fmt == DType.MXFP8:
        tile = min(2048, next_power_of_2(k))
        with torch.cuda.device(x.device):
            _pack_mxfp8_rows[(m, triton.cdiv(k, tile))](
                x, records, k, stride, tile, mxfp8_training, num_warps=2
            )
    elif fmt == DType.NVFP4:
        pack_nvfp4_rows(x, records, stride)
    else:
        raise ValueError(f"unsupported source row format {fmt}")
    return records
