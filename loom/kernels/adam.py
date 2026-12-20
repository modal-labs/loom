"""AdamW on an FP32 master whose moments are stored in BF16."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _round_bf16(x: tl.tensor, noise: tl.tensor) -> tl.tensor:
    # Round the magnitude up with probability equal to the discarded fraction.
    bits = x.to(tl.uint32, bitcast=True)
    low = bits & 0xFFFF
    bits = bits - low + ((noise < low).to(tl.uint32) << 16)
    return bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["n", "seed", "first"])
def _adamw(
    master: tl.tensor,
    grad: tl.tensor,
    exp_avg: tl.tensor,
    exp_avg_sq: tl.tensor,
    n: tl.int64,
    seed: tl.int64,
    first: tl.int64,
    decay: tl.float32,
    lerp: tl.float32,
    beta2: tl.float32,
    square: tl.float32,
    eps: tl.float32,
    step_size: tl.float32,
    correction: tl.float32,
    BLOCK: tl.constexpr,
) -> None:
    # One Philox4x32-10 block rounds both moments of four weights.
    block = tl.program_id(0).to(tl.int64) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    a, b, c, d = tl.randint4x(seed, (first + block).to(tl.uint64), n_rounds=10)
    noise = tl.join(tl.join(a, c), tl.join(b, d)).reshape(BLOCK)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    g = tl.load(grad + i, valid, 0.0).to(tl.float32)
    m = tl.load(exp_avg + i, valid, 0.0).to(tl.float32)
    v = tl.load(exp_avg_sq + i, valid, 0.0).to(tl.float32)
    w = tl.load(master + i, valid, 0.0)
    w -= decay * w
    m += lerp * (g - m)
    v = beta2 * v + square * g * g
    w -= step_size * m / (tl.sqrt(v) * correction + eps)
    tl.store(master + i, w, valid)
    tl.store(exp_avg + i, _round_bf16(m, noise & 0xFFFF), valid)
    tl.store(exp_avg_sq + i, _round_bf16(v, noise >> 16), valid)


def adamw_bf16_moments(
    master: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    step: int,
    first_block: int,
) -> int:
    """Update the master in place and return the Philox blocks consumed."""
    n, block = master.numel(), 1024
    if not n:
        return 0
    beta1, beta2 = betas
    with torch.cuda.device(master.device):
        _adamw[(triton.cdiv(n, block),)](
            master,
            grad.contiguous(),
            exp_avg,
            exp_avg_sq,
            n,
            # Replicas of a weight must draw alike, so no per-process seed.
            0x4C4F4F4D << 32 | step,
            first_block,
            lr * weight_decay,
            1 - beta1,
            beta2,
            1 - beta2,
            eps,
            lr / (1 - beta1**step),
            (1 - beta2**step) ** -0.5,
            block,
        )
    return triton.cdiv(n, 4)
