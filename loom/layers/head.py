"""Vocabulary projections for scoring and supervised training."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import partial
from itertools import repeat
from typing import Any, TypeGuard

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..block_scaled_tensor import BlockScaledTensor
from .adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)
from .linear import Linear, LoRALinear, can_bypass_forward


def validate_head(width: int, vocab_size: int | None, softcap: float | None) -> int:
    vocab = width if vocab_size is None else vocab_size
    if not 1 <= vocab <= width:
        raise ValueError(f"vocab_size must be between 1 and {width}")
    if softcap is not None and not (math.isfinite(softcap) and softcap > 0):
        raise ValueError("softcap must be finite and positive")
    return vocab


def finalize_logits(
    logits: Tensor, vocab_size: int | None, softcap: float | None
) -> Tensor:
    """Exclude padding before scoring, including for heads without out_features."""
    vocab = validate_head(logits.size(-1), vocab_size, softcap)
    if vocab != logits.size(-1):
        logits = logits[..., :vocab]
    if softcap is not None:
        logits = softcap * torch.tanh(logits.float() / softcap)
    return logits


def _supports_projection(
    head: nn.Module, states: Tensor
) -> TypeGuard[nn.Linear | LoRALinear]:
    # Calling the kernel directly would bypass custom forward logic and hooks.
    if (
        not states.is_cuda
        or torch.is_autocast_enabled(states.device.type)
        or type(head) not in (nn.Linear, Linear, LoRALinear)
        or not can_bypass_forward(head)
        or isinstance(head.weight, BlockScaledTensor)
        or head.weight.dtype != states.dtype
    ):
        return False
    if isinstance(head, LoRALinear):
        return (
            states.dtype == torch.bfloat16
            and head.bias is None
            and not head.weight.requires_grad
            and all(
                dtype == states.dtype
                for i in range(head.num_adapters)
                for dtype in head.adapter_for_slot(i).compute_dtypes.values()
            )
        )
    return states.dtype in (torch.bfloat16, torch.float16) and (
        not isinstance(head, Linear) or not head.compute_dtypes
    )


def _project_head(
    head: nn.Linear | LoRALinear,
    vocab_size: int,
    softcap: float | None,
    rows: Tensor,
    labels: Tensor | None,
    route: AdapterRouting | None,
) -> Tensor:
    from ..kernels.head import HeadLogprobs
    from ..kernels.moe.grouped_linear import grouped_linear

    weight = head.weight[:vocab_size]
    bias = head.bias[:vocab_size] if head.bias is not None else None
    low = b = ends = None
    if isinstance(head, LoRALinear):
        if route is None:
            route = AdapterRouting(
                rows.new_zeros(rows.size(0), dtype=torch.long), ((0, 0, rows.size(0)),)
            )
        a, b = head.packed_weights(route)
        ends = route.ends
        low = grouped_linear(rows, a, ends)
        b = b[:, :vocab_size].bfloat16()
        if pad := -vocab_size % 8:
            b = F.pad(b, (0, 0, 0, pad))
    return HeadLogprobs.apply(rows, weight, bias, labels, softcap, low, b, ends)


def project_logits(
    hidden: Tensor,
    lm_head: nn.Module,
    vocab_size: int | None,
    softcap: float | None,
    *,
    fp32: bool,
) -> Tensor:
    """Return full logits, optionally keeping the FP32 projection accumulator."""
    if not fp32:
        return finalize_logits(lm_head(hidden), vocab_size, softcap)
    if _supports_projection(lm_head, hidden):
        vocab = validate_head(lm_head.out_features, vocab_size, softcap)
        logits = _project_head(
            lm_head,
            vocab,
            None,
            hidden.reshape(-1, hidden.size(-1)),
            None,
            current_adapter_routing(),
        ).view(*hidden.shape[:-1], vocab)
    elif (
        hidden.device.type == "cpu"
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and type(lm_head) in (nn.Linear, Linear, LoRALinear)
        and can_bypass_forward(lm_head)
    ):
        # CPU reference for low-precision checkpoints without mm(out_dtype=...).
        params = {name: p.float() for name, p in lm_head.named_parameters()}
        with torch.autocast("cpu", enabled=False):
            logits = torch.func.functional_call(lm_head, params, (hidden.float(),))
    else:
        logits = lm_head(hidden).float()
    return finalize_logits(logits, vocab_size, softcap)


class _ChunkedSFTLoss(torch.autograd.Function):
    """Compute each head VJP while its logits are live, before visiting the next chunk."""

    @staticmethod
    def forward(
        ctx: Any,
        states: Tensor,
        targets: Tensor,
        chunk_size: int,
        project: Callable,
        routes: Iterator,
        scale: float,
        *params: Tensor,
    ) -> Tensor:
        from ..tracing import operator_range

        total = states.new_zeros((), dtype=torch.float32)
        dx = torch.empty_like(states)
        grads: list[Tensor | None] = [None] * len(params)
        for rows, labels, dest in zip(
            states.split(chunk_size),
            targets.flatten().split(chunk_size),
            dx.split(chunk_size),
            strict=True,
        ):
            # Detaching here keeps the decoder graph intact for a single backward.
            with torch.enable_grad(), operator_range("head.forward"):
                x = rows.detach().requires_grad_()
                loss = -project(x, labels, next(routes)).sum()
                scaled_loss = loss * scale
            with operator_range("head.backward"):
                total.add_(loss.detach())
                drows, *chunk_grads = torch.autograd.grad(
                    scaled_loss, (x, *params), allow_unused=True
                )
                dest.copy_(drows)
                for i, grad in enumerate(chunk_grads):
                    if grad is not None:
                        if (accumulated := grads[i]) is None:
                            grads[i] = grad
                        else:
                            accumulated.add_(grad)
        # Keep the actual parameter accumulation in the outer graph.
        ctx.save_for_backward(dx, *grads)
        return total * scale

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, upstream: Tensor) -> tuple[Tensor | None, ...]:
        dx, *grads = ctx.saved_tensors
        return (
            dx * upstream,
            None,
            None,
            None,
            None,
            None,
            *(g * upstream if g is not None else None for g in grads),
        )


def chunked_target_logprobs(
    hidden: Tensor,
    lm_head: nn.Module,
    input_ids: Tensor,
    head_chunk_size: int,
    *,
    target_ids: Tensor | None = None,
    loss_scale: float | None = None,
    target_mask: Tensor | None = None,
    vocab_size: int | None = None,
    softcap: float | None = None,
) -> Tensor:
    """Project one vocabulary chunk at a time.

    Without explicit targets, score the next token in each row. Pass [B,S]
    or [B,S,K] IDs to score aligned tokens or sets of candidates. Only the
    one-target SFT objective can compute its adjoint immediately in forward.
    """
    if head_chunk_size <= 0:
        raise ValueError("head_chunk_size must be positive")
    if target_ids is not None and target_ids.shape != hidden.shape[:-1]:
        if (
            target_ids.shape[:-1] != hidden.shape[:-1]
            or not target_ids.size(-1)
            or loss_scale is not None
        ):
            raise ValueError(
                "expected one target per row or [B,S,K] candidates for scoring"
            )
    targets = input_ids[:, 1:] if target_ids is None else target_ids
    if target_mask is not None:
        if loss_scale is None:
            raise ValueError("target_mask requires an SFT loss scale")
        targets = targets.masked_fill(~target_mask, -100)
    states = (hidden[:, :-1] if target_ids is None else hidden).reshape(
        -1, hidden.size(-1)
    )

    routing = current_adapter_routing() if isinstance(lm_head, LoRALinear) else None
    if routing is not None and target_ids is None:
        routing = routing.without_last_column(input_ids.size(1))

    def project_linear(
        rows: Tensor, labels: Tensor, route: AdapterRouting | None
    ) -> Tensor:
        # Autograd replays this function after the model forward's context has exited.
        with use_adapter_routing(route):
            logits = finalize_logits(lm_head(rows), vocab_size, softcap)
            if logits.is_cuda:
                from ..kernels.logprobs import logprobs_extract

                ids = labels[:, None] if labels.ndim == 1 else labels
                return logprobs_extract(logits.float(), ids).view_as(labels)
            if labels.ndim == 2:
                ignore = labels == -100
                scores = F.log_softmax(logits.float(), dim=-1)
                selected = scores.gather(1, labels.masked_fill(ignore, 0).long())
                return selected.masked_fill(ignore, 0)
            return -F.cross_entropy(logits.float(), labels, reduction="none")

    project: Callable[[Tensor, Tensor, AdapterRouting | None], Tensor] = project_linear
    if _supports_projection(lm_head, states):
        vocab_size = validate_head(lm_head.out_features, vocab_size, softcap)
        if (
            targets.dtype not in (torch.int32, torch.int64)
            or targets.device != hidden.device
        ):
            raise ValueError(
                "head targets must be int32 or int64 on the hidden-state device"
            )
        torch._assert_async(
            ((targets == -100) | ((targets >= 0) & (targets < vocab_size))).all(),
            "invalid target for the LM head",
        )
        project = partial(_project_head, lm_head, vocab_size, softcap)
    return _project_chunks(
        states,
        targets,
        head_chunk_size,
        project,
        routing,
        lm_head,
        loss_scale,
    )


def _project_chunks(
    states: Tensor,
    targets: Tensor,
    chunk_size: int,
    project: Callable[[Tensor, Tensor, AdapterRouting | None], Tensor],
    routing: AdapterRouting | None,
    lm_head: nn.Module,
    loss_scale: float | None,
) -> Tensor:
    routes: Iterator[AdapterRouting | None] = (
        routing.chunks(chunk_size) if routing is not None else repeat(None)
    )
    if loss_scale is not None:
        params = tuple(p for p in lm_head.parameters() if p.requires_grad)
        return _ChunkedSFTLoss.apply(
            states, targets, chunk_size, project, routes, loss_scale, *params
        )

    labels_by_row = targets.reshape(states.size(0), *targets.shape[2:])
    logprobs = []
    # A single SplitBackward joins chunk gradients. Independent slices would
    # each zero and accumulate a full hidden-state gradient in backward.
    for rows, labels in zip(
        states.split(chunk_size),
        labels_by_row.split(chunk_size),
        strict=True,
    ):
        route = next(routes)
        if torch.is_grad_enabled():
            values = checkpoint(project, rows, labels, route, use_reentrant=False)
        else:
            values = project(rows, labels, route)
        logprobs.append(values)
    return torch.cat(logprobs).view_as(targets)
