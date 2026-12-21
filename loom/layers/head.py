"""Vocabulary projections for scoring and supervised training."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import repeat
from typing import Any, TypeGuard

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .. import IGNORE_INDEX
from ..block_scaled_tensor import BlockScaledTensor
from ..flops import FlopBatch, FlopCount
from .adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)
from .linear import Linear, LoRALinear, can_bypass_forward, linear_flops


def head_flops(
    batch: FlopBatch, width: int, vocab_size: int, input_grad: bool
) -> FlopCount:
    """Each document's last token has no next-token target."""
    return linear_flops(
        batch,
        width,
        vocab_size,
        rows=batch.tokens - len(batch.lengths),
        input_grad=input_grad,
        rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
    )


def validate_head(width: int, vocab_size: int | None, softcap: float | None) -> int:
    vocab = width if vocab_size is None else vocab_size
    if not 1 <= vocab <= width:
        raise ValueError(f"vocab_size must be between 1 and {width}")
    if softcap is not None and not (math.isfinite(softcap) and softcap > 0):
        raise ValueError("softcap must be finite and positive")
    return vocab


def finalize_logits(
    logits: Tensor,
    vocab_size: int | None,
    softcap: float | None,
    logit_scale: float = 1.0,
) -> Tensor:
    """Exclude padding before scoring, including for heads without out_features."""
    vocab = validate_head(logits.size(-1), vocab_size, softcap)
    if vocab != logits.size(-1):
        logits = logits[..., :vocab]
    if logit_scale != 1.0:
        logits = logits.float() * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits.float() / softcap)
    return logits


def supports_head_projection(
    head: nn.Module, states: Tensor
) -> TypeGuard[nn.Linear | LoRALinear]:
    if (
        not states.is_cuda
        or torch.is_autocast_enabled(states.device.type)
        or type(head) not in (nn.Linear, Linear, LoRALinear)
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


def project_head(
    head: nn.Linear | LoRALinear,
    rows: Tensor,
    labels: Tensor | None = None,
    route: AdapterRouting | None = None,
    *,
    vocab_size: int | None = None,
    softcap: float | None = None,
    logit_scale: float = 1.0,
) -> Tensor:
    """Project to FP32 logits or compute selected logprobs for the given labels."""
    from ..kernels.grouped_linear import grouped_linear
    from ..kernels.head import HeadLogprobs

    if vocab_size is None:
        vocab_size = head.out_features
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
    return HeadLogprobs.apply(
        rows, weight, bias, labels, softcap, logit_scale, low, b, ends
    )


class _ChunkedLoss(torch.autograd.Function):
    """Compute each head VJP while its logits are live, before visiting the next chunk."""

    @staticmethod
    def forward(
        ctx: Any,
        states: Tensor,
        chunk_size: int,
        objective: Callable[[Tensor, int], Tensor],
        scale: float,
        *params: Tensor,
    ) -> Tensor:
        from ..tracing import operator_range

        total = states.new_zeros((), dtype=torch.float32)
        dx = torch.empty_like(states)
        grads: list[Tensor | None] = [None] * len(params)
        chunks = zip(states.split(chunk_size), dx.split(chunk_size), strict=True)
        for i, (rows, dest) in enumerate(chunks):
            # Detaching here keeps the decoder graph intact for a single backward.
            with torch.enable_grad(), operator_range("head.forward"):
                x = rows.detach().requires_grad_()
                loss = objective(x, i * chunk_size)
                scaled_loss = loss * scale
            with operator_range("head.backward"):
                total.add_(loss.detach())
                drows, *chunk_grads = torch.autograd.grad(
                    scaled_loss, (x, *params), allow_unused=True
                )
                if drows is None:
                    raise ValueError("Chunk loss must depend on the projected logits")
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
            *(g * upstream if g is not None else None for g in grads),
        )


def selected_logprobs(logits: Tensor, labels: Tensor) -> Tensor:
    """Select one or K targets per row from finalized logits."""
    if logits.is_cuda:
        from ..kernels.logprobs import logprobs_extract

        return logprobs_extract(logits.float(), labels)
    if labels.ndim == 1:
        return -F.cross_entropy(
            logits.float(), labels, ignore_index=IGNORE_INDEX, reduction="none"
        )
    ignore = labels == IGNORE_INDEX
    scores = F.log_softmax(logits.float(), dim=-1)
    selected = scores.gather(1, labels.masked_fill(ignore, 0).long())
    return selected.masked_fill(ignore, 0)


@dataclass(frozen=True)
class _HeadLoss:
    """Reduce one projection at a time and release its vocabulary activations.

    The callback receives selected log probabilities and a row offset.
    Set `needs_logits` for objectives that consume the full vocabulary
    instead. Standalone training scales gradients by the global target
    count before the head backward rounds them to model precision.
    """

    fn: Callable[[Tensor, int], Tensor]
    needs_logits: bool = False
    scale: float = 1.0


def chunked_target_logprobs(
    hidden: Tensor,
    lm_head: nn.Module,
    input_ids: Tensor,
    head_chunk_size: int,
    *,
    target_ids: Tensor | None = None,
    head_loss: _HeadLoss | None = None,
    vocab_size: int | None = None,
    softcap: float | None = None,
    logit_scale: float = 1.0,
) -> Tensor:
    """Project chunks of positions, returning target scores or a scalar loss."""
    if head_chunk_size <= 0:
        raise ValueError("head_chunk_size must be positive")
    if target_ids is not None and target_ids.shape != hidden.shape[:-1]:
        if target_ids.shape[:-1] != hidden.shape[:-1] or not target_ids.size(-1):
            raise ValueError(
                "expected one target per row or [B,S,K] candidates for scoring"
            )
    targets = input_ids[:, 1:] if target_ids is None else target_ids
    states = (hidden[:, :-1] if target_ids is None else hidden).flatten(0, 1)
    routing = current_adapter_routing() if isinstance(lm_head, LoRALinear) else None
    if routing is not None and target_ids is None:
        routing = routing.without_last_column(input_ids.size(1))
    routes = routing.chunks(head_chunk_size) if routing is not None else repeat(None)

    fast_head = (
        lm_head
        if supports_head_projection(lm_head, states) and can_bypass_forward(lm_head)
        else None
    )
    if fast_head is not None:
        vocab_size = validate_head(fast_head.out_features, vocab_size, softcap)
        if (
            targets.dtype not in (torch.int32, torch.int64)
            or targets.device != hidden.device
        ):
            raise ValueError(
                "head targets must be int32 or int64 on the hidden-state device"
            )
        torch._assert_async(
            (
                (targets == IGNORE_INDEX) | ((targets >= 0) & (targets < vocab_size))
            ).all(),
            "invalid target for the LM head",
        )

    raw = head_loss is not None and head_loss.needs_logits

    def project(rows: Tensor, labels: Tensor, route: AdapterRouting | None) -> Tensor:
        if fast_head is not None:
            if not raw:
                return project_head(
                    fast_head,
                    rows,
                    labels,
                    route,
                    vocab_size=vocab_size,
                    softcap=softcap,
                    logit_scale=logit_scale,
                )
            logits = project_head(fast_head, rows, route=route, vocab_size=vocab_size)
        else:
            # Checkpoint replay runs after the original routing context exits.
            with use_adapter_routing(route):
                logits = lm_head(rows)
        logits = finalize_logits(logits, vocab_size, softcap, logit_scale)
        return logits.float() if raw else selected_logprobs(logits, labels)

    labels = targets.flatten(0, 1)
    if head_loss is not None:

        def objective(rows: Tensor, start: int) -> Tensor:
            values = project(rows, labels[start : start + rows.size(0)], next(routes))
            return head_loss.fn(values, start)

        if torch.is_grad_enabled():
            params = tuple(p for p in lm_head.parameters() if p.requires_grad)
            return _ChunkedLoss.apply(
                states, head_chunk_size, objective, head_loss.scale, *params
            )
        total = states.new_zeros((), dtype=torch.float32)
        for i, rows in enumerate(states.split(head_chunk_size)):
            total.add_(objective(rows, i * head_chunk_size))
        return total * head_loss.scale

    # Only direct differentiable scoring needs to replay the projection.
    logprobs = []
    for rows, ids in zip(
        states.split(head_chunk_size), labels.split(head_chunk_size), strict=True
    ):
        route = next(routes)
        if torch.is_grad_enabled():
            values = checkpoint(project, rows, ids, route, use_reentrant=False)
        else:
            values = project(rows, ids, route)
        logprobs.append(values)
    return torch.cat(logprobs).view_as(targets)
