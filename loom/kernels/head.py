"""Chunked frozen LM head: compute BF16 per-row adjoints while the logits are live."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _tile_lse(
    logits, partial, vocab: tl.constexpr, tiles: tl.constexpr, BLOCK: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(
        logits + row.to(tl.int64) * vocab + col, col < vocab, other=-float("inf")
    ).to(tl.float32)
    maximum = tl.max(z, axis=0)
    lse = maximum + tl.log(tl.sum(tl.exp(z - maximum), axis=0))
    tl.store(partial + row * tiles + tile, lse)


@triton.jit
def _row_lse(
    logits,
    partial,
    labels,
    row_lse,
    logprobs,
    vocab: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    lse = tl.load(partial + row * tiles + col, col < tiles, other=-float("inf"))
    maximum = tl.max(lse, axis=0)
    total = maximum + tl.log(tl.sum(tl.exp(lse - maximum), axis=0))
    target = tl.load(labels + row)
    selected = tl.load(
        logits + row.to(tl.int64) * vocab + target,
        (target >= 0) & (target < vocab),
        other=0,
    ).to(tl.float32)
    tl.store(row_lse + row, total)
    tl.store(logprobs + row, tl.where(target == -100, 0.0, selected - total))


@triton.jit
def _replace_logits_with_adjoint(
    logits, labels, row_lse, vocab: tl.constexpr, BLOCK: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    ptr = logits + row.to(tl.int64) * vocab + col
    mask = col < vocab
    target = tl.load(labels + row)
    z = tl.load(ptr, mask, other=0.0).to(tl.float32)
    p = tl.exp(z - tl.load(row_lse + row))
    tl.store(
        ptr, tl.where(target == -100, 0.0, (col == target).to(tl.float32) - p), mask
    )


@triton.jit
def _scale_adjoint(
    adjoint, row_grad, out, size, width: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(adjoint + i, i < size, other=0.0).to(tl.float32)
    g = tl.load(row_grad + i // width, i < size, other=0.0).to(tl.float32)
    tl.store(out + i, a * g, i < size)


class _FrozenHeadLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight, bias, labels, chunk_size, need_grad):
        n, width = states.shape
        vocab = weight.size(0)
        block = 1024
        tiles = triton.cdiv(vocab, block)
        values = torch.empty(n, dtype=torch.float32, device=states.device)
        if need_grad:
            adjoint = torch.empty((n, width), device=states.device, dtype=states.dtype)
        # The logit workspace changes in-place into dlogp/dlogits. The only saved
        # training tensor has hidden width, independent of vocabulary size.
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            count = stop - start
            logits = F.linear(states[start:stop], weight, bias)
            partial = torch.empty(
                (count, tiles), device=states.device, dtype=torch.float32
            )
            row_lse = torch.empty(count, device=states.device, dtype=torch.float32)
            _tile_lse[(count, tiles)](logits, partial, vocab, tiles, BLOCK=block)
            _row_lse[(count,)](
                logits,
                partial,
                labels[start:stop],
                row_lse,
                values[start:stop],
                vocab,
                tiles,
                BLOCK=triton.next_power_of_2(tiles),
            )
            if need_grad:
                _replace_logits_with_adjoint[(count, tiles)](
                    logits, labels[start:stop], row_lse, vocab, BLOCK=block
                )
                torch.mm(logits, weight, out=adjoint[start:stop])
            del logits
        if need_grad:
            ctx.save_for_backward(adjoint)
        return values

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (adjoint,) = ctx.saved_tensors
        out = torch.empty_like(adjoint)
        _scale_adjoint[(triton.cdiv(out.numel(), 512),)](
            adjoint, grad.contiguous(), out, out.numel(), out.size(1), BLOCK=512
        )
        return out, None, None, None, None, None


def frozen_target_logprobs(hidden, lm_head, input_ids, chunk_size):
    """Return next-token log probabilities for a frozen classifier on CUDA.

    The hidden adjoint is row-local. Moving its projection into forward saves a
    classifier replay during first-order backward. The upstream weight is then
    applied after the low-precision adjoint GEMM, changing the rounding order.
    """
    if type(lm_head) is not torch.nn.Linear or any(
        p.requires_grad for p in lm_head.parameters()
    ):
        raise ValueError("The fused LM head requires a frozen linear classifier")
    if not hidden.is_cuda or hidden.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("The fused LM head requires BF16 or FP16 CUDA activations")
    if chunk_size < 1:
        raise ValueError("Fused head chunk size must be positive")
    labels = input_ids[:, 1:].contiguous()
    vocab = lm_head.out_features
    torch._assert_async(
        ((labels == -100) | ((labels >= 0) & (labels < vocab))).all(),
        "Invalid target for the LM head",
    )
    states = hidden[:, :-1].reshape(-1, hidden.size(-1))
    return _FrozenHeadLogprobs.apply(
        states,
        lm_head.weight,
        lm_head.bias,
        labels.view(-1),
        chunk_size,
        torch.is_grad_enabled() and states.requires_grad,
    ).view_as(labels)
