"""Chunked vocabulary projections for scoring and supervised training."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import repeat
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)
from .linear import LoRALinear


class CombinedHead:
    """Share one packed [W, B] across consecutive chunks of the same adapter."""

    def __init__(self, head: torch.nn.Module, states: Tensor) -> None:
        if (
            not isinstance(head, LoRALinear)
            or head.bias is not None
            or head.weight.requires_grad
            or not states.is_cuda
            or states.dtype != torch.bfloat16
            or head.weight.dtype != torch.bfloat16
            or torch.is_autocast_enabled("cuda")
            or any(
                dtype != torch.bfloat16
                for i in range(head.num_adapters)
                for dtype in head.adapter_for_slot(i).compute_dtypes.values()
            )
        ):
            raise ValueError(
                "combined head requires a bias-free frozen CUDA BF16 LoRA projection with BF16 operands"
            )
        self.head = head
        self.slot: int | None = None
        self.packed: Tensor

    def __call__(self, rows: Tensor, labels: Tensor, slot: int) -> Tensor:
        from ..kernels.head import CombinedLogprobs

        factors = self.head.adapter_for_slot(slot)
        a, b = factors.lora_A.weight, factors.lora_B.weight
        if slot != self.slot:
            # This cache belongs to one invocation of chunked_target_logprobs.
            # Do not retain a copy on the module across optimizer steps.
            weight = self.head.weight
            self.packed = (
                torch.cat((weight, b.detach().bfloat16()), dim=1)
                if b.size(1)
                else weight
            )
            self.slot = slot
        z = rows @ a.bfloat16().T if a.size(0) else rows[:, :0]
        return CombinedLogprobs.apply(rows, z, self.packed, b, labels.contiguous())


class _ChunkedSFTLoss(torch.autograd.Function):
    """Compute each head VJP while its logits are live, before visiting the next chunk."""

    @staticmethod
    def forward(
        ctx: Any,
        states: Tensor,
        targets: Tensor,
        chunk_size: int | tuple[int, ...],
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
        # Keep the actual parameter accumulation and DDP hooks in the outer graph.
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
) -> Tensor:
    """Project one vocabulary chunk at a time.

    Without explicit targets, score the next token in each row. Pass [B,S]
    or [B,S,K] IDs to score aligned tokens or sets of candidates. Only the
    one-target SFT objective can compute its adjoint immediately in forward.
    """
    if head_chunk_size <= 0:
        raise ValueError("head_chunk_size must be positive")
    backend = getattr(lm_head, "loom_head_backend", "eager")
    if target_ids is not None and target_ids.shape != hidden.shape[:-1]:
        if (
            target_ids.shape[:-1] != hidden.shape[:-1]
            or not target_ids.size(-1)
            or loss_scale is not None
            or backend == "fused"
        ):
            raise ValueError(
                "expected one target per row or [B,S,K] candidates for scoring"
            )
    if backend == "fused":
        if loss_scale is not None:
            raise ValueError("the frozen fused head returns per-target logprobs")
        from ..kernels.head import frozen_target_logprobs

        return frozen_target_logprobs(
            hidden, lm_head, input_ids, head_chunk_size, target_ids=target_ids
        )

    targets = input_ids[:, 1:] if target_ids is None else target_ids
    if target_mask is not None:
        if loss_scale is None:
            raise ValueError("target_mask requires an SFT loss scale")
        targets = targets.masked_fill(~target_mask, -100)
    if backend in ("quack", "combined"):
        if (
            targets.dtype not in (torch.int32, torch.int64)
            or targets.device != hidden.device
        ):
            raise ValueError(
                "head targets must be int32 or int64 on the hidden-state device"
            )
        vocab_size = getattr(lm_head, "out_features")
        torch._assert_async(
            ((targets == -100) | ((targets >= 0) & (targets < vocab_size))).all(),
            "invalid target for the LM head",
        )
    states = (hidden[:, :-1] if target_ids is None else hidden).reshape(
        -1, hidden.size(-1)
    )

    routing = current_adapter_routing() if isinstance(lm_head, LoRALinear) else None
    if routing is not None and target_ids is None:
        routing = routing.without_last_column(input_ids.size(1))
    if backend == "quack":
        from quack.cross_entropy import cross_entropy

    def project_linear(
        rows: Tensor, labels: Tensor, route: AdapterRouting | None
    ) -> Tensor:
        # Autograd replays this function after the model forward's context has exited.
        with use_adapter_routing(route):
            logits = lm_head(rows)
            if labels.ndim == 2:
                if logits.is_cuda:
                    from ..kernels.logprobs import logprobs_extract

                    return logprobs_extract(logits.float(), labels)
                ignore = labels == -100
                scores = F.log_softmax(logits.float(), dim=-1)
                selected = scores.gather(1, labels.masked_fill(ignore, 0).long())
                return selected.masked_fill(ignore, 0)
            if backend == "quack":
                return -cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                    inplace_backward=loss_scale is not None,
                )
            return -F.cross_entropy(logits.float(), labels, reduction="none")

    if backend == "combined":
        widths: int | tuple[int, ...] = head_chunk_size
        project = CombinedHead(lm_head, states)
        # Split on adapter boundaries too, so each VJP needs only one packed weight.
        routes: Iterator[int] = repeat(0)
        if routing is not None:
            chunks = [
                (slot, min(head_chunk_size, stop - i))
                for slot, start, stop in routing.spans
                for i in range(start, stop, head_chunk_size)
            ]
            widths = tuple(size for _, size in chunks)
            routes = (slot for slot, _ in chunks)
        return _project_chunks(
            states, targets, widths, project, routes, lm_head, loss_scale
        )

    linear_routes = (
        routing.chunks(head_chunk_size) if routing is not None else repeat(None)
    )
    return _project_chunks(
        states,
        targets,
        head_chunk_size,
        project_linear,
        linear_routes,
        lm_head,
        loss_scale,
    )


def _project_chunks[Route](
    states: Tensor,
    targets: Tensor,
    widths: int | tuple[int, ...],
    project: Callable[[Tensor, Tensor, Route], Tensor],
    routes: Iterator[Route],
    lm_head: nn.Module,
    loss_scale: float | None,
) -> Tensor:
    if loss_scale is not None:
        params = (p for p in lm_head.parameters() if p.requires_grad)
        return _ChunkedSFTLoss.apply(
            states, targets, widths, project, routes, loss_scale, *params
        )

    labels_by_row = targets.reshape(states.size(0), *targets.shape[2:])
    logprobs = []
    # A single SplitBackward joins chunk gradients. Independent slices would
    # each zero and accumulate a full hidden-state gradient in backward.
    for rows, labels in zip(
        states.split(widths),
        labels_by_row.split(widths),
        strict=True,
    ):
        route = next(routes)
        if torch.is_grad_enabled():
            values = checkpoint(project, rows, labels, route, use_reentrant=False)
        else:
            values = project(rows, labels, route)
        logprobs.append(values)
    return torch.cat(logprobs).view_as(targets)
