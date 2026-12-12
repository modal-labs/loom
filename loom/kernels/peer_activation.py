"""Keep post-LoRA gate/up values and reconstruct SwiGLU for the down adapter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..numerics import DType
from .gated_mxfp8_backward import _save_preact_mxfp8
from .moe_activation import _gate_terms


@triton.jit
def _lora_swiglu_save_preact(
    Pre: tl.tensor,
    Gate: tl.tensor,
    Up: tl.tensor,
    Mixed: tl.tensor,
    Act: tl.tensor,
    Scales: tl.tensor,
    size: tl.tensor,
    ACTIVATION: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    base = tl.program_id(0).to(tl.int64) * TILE
    idx = base + tl.arange(0, TILE)
    pair = 2 * base + tl.arange(0, 2 * TILE)
    # Interleaved gate/up can exceed 2**31 elements even when size fits int32.
    valid = pair < 2 * size.to(tl.int64)
    g, u = tl.split(tl.load(Pre + pair, valid, 0).reshape(TILE, 2))
    # Round the LoRA sums in BF16 before evaluating SwiGLU in FP32.
    g = (g + tl.load(Gate + idx, idx < size, 0)).to(tl.float32)
    u = (u + tl.load(Up + idx, idx < size, 0)).to(tl.float32)
    if Scales is None:
        tl.store(Mixed + pair, tl.join(g, u).reshape(2 * TILE), valid)
    else:
        _save_preact_mxfp8(Mixed, Scales, g, u, base, size, TILE)
    gate, up, _, _ = _gate_terms(g, u, ACTIVATION, False)
    tl.store(Act + idx, (gate * up).to(tl.bfloat16), idx < size)


def activate_and_save(
    pre: Tensor,
    gate: Tensor,
    up: Tensor,
    activation: str,
    dtype: DType,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Emit BF16 SwiGLU and save the combined gate/up values for its derivative."""
    act = torch.empty_like(gate)
    if dtype == DType.MXFP8:
        if pre.size(1) % 32:
            raise ValueError("MXFP8 activation saves require width divisible by 32")
        mixed = torch.empty_like(pre, dtype=torch.float8_e4m3fn)
        scales = pre.new_empty((pre.size(0), pre.size(1) // 32), dtype=torch.uint8)
    else:
        mixed, scales = torch.empty_like(pre), None
    _lora_swiglu_save_preact[(triton.cdiv(act.numel(), 512),)](
        pre,
        gate,
        up,
        mixed,
        act,
        scales,
        act.numel(),
        activation,
        512,
        num_warps=1 if scales is not None else 4,
    )
    return act, mixed, scales
