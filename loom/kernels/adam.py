"""Fused CUDA AdamW with FP32 updates and optional stochastic BF16 moment stores."""

from __future__ import annotations

from itertools import batched

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from .sr_triton import bf16_from_words, philox_word, round_to_bf16_sr


@triton.jit
def _offsets(index: tl.tensor, shape: tl.tuple, strides: tl.tuple) -> tl.tensor:
    offset = tl.full(index.shape, 0, tl.int64)
    for i in tl.static_range(len(strides) - 1, 0, -1):
        offset += (index % shape[i]) * strides[i]
        index //= shape[i]
    return offset + index * strides[0]


# Preserve n alignment so the tail mask allows vectorized loads and stores.
@triton.jit(do_not_specialize=["key", "offset"])
def _adamw(
    Batch: tl.tensor,
    Master: tl.tensor,
    Grad: tl.tensor,
    M: tl.tensor,
    V: tl.tensor,
    Step: tl.tensor,
    MaxV: tl.tensor,
    FoundInf: tl.tensor,
    scale: tl.tensor,
    n: tl.int64,
    key: tl.int64,
    offset: tl.int64,
    shape: tl.tuple,
    strides: tl.tuple,
    layout: tl.tuple,
    hyperparams: tl.tuple,
    MAXIMIZE: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    master_strides, grad_strides, moment_strides = layout
    if FoundInf is not None:
        if tl.load(FoundInf) != 0:
            return
    lr, decay, eps, b1, b2 = hyperparams
    if tl.constexpr(lr.dtype.is_ptr()):
        lr = tl.load(lr).to(tl.float32)
    if tl.constexpr(scale.dtype.is_ptr()):
        scale = tl.load(scale).to(tl.float32)
    start = tl.program_id(0).to(tl.int64) * BLOCK
    if Batch is not None:
        # One row per contiguous parameter in this bucket. Use the input
        # pointer types for both FP32 and BF16 moment storage.
        row = Batch + tl.program_id(1) * 8
        n = tl.load(row + 5)
        if start >= n:
            return
        Master = tl.load(row + 0).to(Master.dtype)
        Grad = tl.load(row + 1).to(Grad.dtype)
        M = tl.load(row + 2).to(M.dtype)
        V = tl.load(row + 3).to(V.dtype)
        Step = tl.load(row + 4).to(Step.dtype)
        key = tl.load(row + 6)
        offset = tl.load(row + 7)
    i = start + tl.arange(0, BLOCK)
    valid = i < n
    step = tl.load(Step).to(tl.float32)
    wi = _offsets(i, shape, master_strides)
    mi = _offsets(i, shape, moment_strides)
    gi = _offsets(i, shape, grad_strides)
    g = tl.load(Grad + gi, valid, 0.0).to(tl.float32)
    g *= scale
    if MAXIMIZE:
        g = -g
    m = tl.load(M + mi, valid, 0.0).to(tl.float32)
    v = tl.load(V + mi, valid, 0.0).to(tl.float32)
    w = tl.load(Master + wi, valid, 0.0)
    # Match the operation order of PyTorch's fused FP32 AdamW.
    w = tl.fma(-lr * decay, w, w)
    m = tl.fma(b1, m, tl.fma(-b1, g, g))
    v = tl.fma(b2, v, tl.fma(-b2, g * g, g * g))
    denom = v
    if MaxV is not None:
        prev = tl.load(MaxV + mi, valid, 0.0)
        denom = tl.where(prev < v, v, prev)
        tl.store(MaxV + mi, denom, valid)
    step_size = tl.div_rn(lr, 1.0 - libdevice.pow(b1, step))
    correction = tl.sqrt_rn(1.0 - libdevice.pow(b2, step))
    denom = tl.div_rn(tl.sqrt_rn(denom), correction) + eps
    w -= tl.div_rn(step_size * m, denom)
    tl.store(Master + wi, w, valid)
    if M.dtype.element_ty == tl.bfloat16:
        seed = key.to(tl.uint64) | step.to(tl.uint64)
        if ALIGNED:
            # Each weight owns two consecutive draws, one per moment.
            offsets = 2 * (offset + start) + 8 * tl.arange(0, BLOCK // 4)
            m, v = tl.split(round_to_bf16_sr(tl.join(m, v), seed, offsets))
        else:
            noise = philox_word(seed, offset + _offsets(i, shape, strides))
            m = bf16_from_words(m, noise << 16)
            v = bf16_from_words(v, noise)
    tl.store(M + mi, m, valid)
    tl.store(V + mi, v, valid)


def adamw(
    weights: list[Tensor],
    grads: list[Tensor],
    ms: list[Tensor],
    vs: list[Tensor],
    steps: list[Tensor],
    draws: list[tuple[int, int, tuple[int, ...]] | None],
    scale: float | Tensor | None,
    group: dict,
    maxima: list[Tensor] | None,
    found_inf: Tensor | None,
) -> None:
    """Apply one update per leaf, batching similar-sized contiguous leaves."""
    device = weights[0].device
    scale = 1.0 if scale is None else scale
    block = 1024
    lr = group["lr"]
    if isinstance(lr, Tensor) and not lr.is_cuda:
        lr = lr.item()
    hyperparams = (
        lr,
        float(group["weight_decay"]),
        float(group["eps"]),
        *group["betas"],
    )

    def stride(t: Tensor) -> tuple[int, ...]:
        return (1,) if t.is_contiguous() else t.stride()

    def launch(i: int, batch: Tensor | None = None, size: int = 0) -> None:
        master = weights[i]
        key, offset, strides = draws[i] or (0, 0, ())
        n = master.numel()
        grid = (triton.cdiv(size or n, block), len(batch) if batch is not None else 1)
        _adamw[grid](
            batch,
            master,
            grads[i],
            ms[i],
            vs[i],
            steps[i].to(device),
            maxima[i] if maxima is not None else None,
            found_inf,
            scale,
            n,
            key,
            offset,
            tuple(master.shape),
            strides or (1,),
            (stride(master), stride(grads[i]), stride(ms[i])),
            hyperparams,
            MAXIMIZE=group["maximize"],
            ALIGNED=not strides and offset % 4 == 0,
            BLOCK=block,
        )

    # Step pointers and gradients may change every step. Build the table
    # from the current bucket and keep the strided path allocation-free.
    with torch.cuda.device(device):
        batches: dict[int, list[int]] = {}
        batchable = len(weights) > 1 and maxima is None and not group["capturable"]
        for i, w in enumerate(weights):
            n = w.numel()
            if not n:
                continue
            _, offset, strides = draws[i] or (0, 0, ())
            if (
                batchable
                and n <= 1 << 20  # Large tensors already amortize a direct launch.
                and steps[i].is_cuda
                and not strides
                and offset % 4 == 0
                and w.is_contiguous()
                and grads[i].is_contiguous()
                and ms[i].is_contiguous()
                and vs[i].is_contiguous()
            ):
                batches.setdefault((n - 1).bit_length(), []).append(i)
            else:
                launch(i)
        for bits, indices in batches.items():
            # CUDA grid.y is bounded at 65535 rows.
            for chunk in batched(indices, 65535):
                if len(chunk) == 1:
                    launch(chunk[0])
                    continue
                rows = []
                for i in chunk:
                    key, offset, _ = draws[i] or (0, 0, ())
                    rows.append(
                        (
                            weights[i].data_ptr(),
                            grads[i].data_ptr(),
                            ms[i].data_ptr(),
                            vs[i].data_ptr(),
                            steps[i].data_ptr(),
                            weights[i].numel(),
                            key,
                            offset,
                        )
                    )
                table = torch.tensor(
                    rows, dtype=torch.int64, device="cpu", pin_memory=True
                )
                launch(chunk[0], table.to(device, non_blocking=True), 1 << bits)
