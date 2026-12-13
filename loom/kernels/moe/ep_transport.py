"""Row-scaled E4M3 transport for expert-parallel all-to-all on CUDA SM89+.

Each contiguous wire row contains one E4M3FN byte per element, zero padding
through a multiple of four bytes, then one FP32 scale in native byte order.
The caller retains the logical width and the decoded dtype across the exchange.
"""

import torch
import triton
import triton.language as tl

from ..triton_utils import next_power_of_2


@triton.jit
def _encode(
    X: tl.tensor,
    Codes: tl.tensor,
    Scales: tl.tensor,
    WIDTH: tl.constexpr,
    PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    finite = tl.abs(x) < float("inf")
    amax = tl.max(tl.where(finite, tl.abs(x), 0), axis=0)
    # Keep divisions well-defined even for subnormal source values. A zero
    # row uses a unit scale and invalid elements retain an E4M3 NaN code.
    scale = tl.where(amax == 0, 1.0, tl.maximum(tl.div_rn(amax, 448.0), 2.0**-126))
    q = tl.minimum(448.0, tl.maximum(-448.0, x / scale)).to(tl.float8e4nv)
    bits = tl.where(finite, q.to(tl.uint8, bitcast=True), 0x7F)
    tl.store(Codes + row * PITCH + col, bits, col < PITCH - 4)
    tl.store(Scales + row * (PITCH // 4), scale)


@triton.jit
def _decode(
    Codes: tl.tensor,
    Scales: tl.tensor,
    Out: tl.tensor,
    WIDTH: tl.constexpr,
    PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    q = tl.load(Codes + row * PITCH + col, col < WIDTH, 0).to(
        tl.float8e4nv, bitcast=True
    )
    scale = tl.load(Scales + row * (PITCH // 4))
    tl.store(Out + row * WIDTH + col, q.to(tl.float32) * scale, col < WIDTH)


def _pitch(width: int) -> int:
    if width <= 0:
        raise ValueError("row width must be positive")
    return triton.cdiv(width, 4) * 4 + 4


def _require_cuda(x: torch.Tensor) -> None:
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) < (8, 9):
        raise ValueError("E4M3 transport requires a CUDA SM89 or newer GPU")


def encode_rows(x: torch.Tensor) -> torch.Tensor:
    """Encode a [rows, width] BF16/FP32 matrix as one uint8 NCCL payload.

    The largest finite magnitude in each nonzero row maps to 448, subject
    to a minimum scale of 2**-126. NaN and infinity map to E4M3 NaN without
    affecting other values in the row. All-zero rows use scale 1.
    """
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expected a 2D BF16 or FP32 matrix")
    rows, width = x.shape
    pitch = _pitch(width)
    _require_cuda(x)
    wire = torch.empty((rows, pitch), dtype=torch.uint8, device=x.device)
    if rows:
        scales = wire[:, -4:].view(torch.float32)
        _encode[(rows,)](
            x.contiguous(),
            wire,
            scales,
            width,
            pitch,
            next_power_of_2(pitch - 4),
        )
    return wire


def decode_rows(wire: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Decode the received matrix, reconstructing in FP32 before the output cast."""
    pitch = _pitch(width)
    if wire.ndim != 2 or wire.dtype != torch.uint8 or wire.size(1) != pitch:
        raise ValueError(f"expected a 2D uint8 wire tensor with pitch {pitch}")
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("decoded dtype must be BF16 or FP32")
    _require_cuda(wire)
    rows = wire.size(0)
    out = torch.empty((rows, width), dtype=dtype, device=wire.device)
    if rows:
        # Received buffers are normally contiguous and naturally aligned. An
        # arbitrary uint8 subview can be contiguous but start at an odd byte.
        if not wire.is_contiguous() or wire.storage_offset() % 4:
            wire = wire.clone(memory_format=torch.contiguous_format)
        scales = wire[:, -4:].view(torch.float32)
        _decode[(rows,)](wire, scales, out, width, pitch, next_power_of_2(width))
    return out
