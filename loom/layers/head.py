"""Chunked vocabulary projections for scoring and supervised training."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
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
from .linear import Linear, LoRALinear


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
        or states.dtype not in (torch.bfloat16, torch.float16)
        or torch.is_autocast_enabled("cuda")
        or type(head) not in (nn.Linear, Linear, LoRALinear)
        or "forward" in vars(head)
        or head._forward_hooks
        or head._forward_pre_hooks
        or head._backward_hooks
        or head._backward_pre_hooks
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
                dtype == torch.bfloat16
                for i in range(head.num_adapters)
                for dtype in head.adapter_for_slot(i).compute_dtypes.values()
            )
        )
    return not isinstance(head, Linear) or not head.compute_dtypes


class _HeadProjection:
    """Use the classifier directly or share a packed [W, B] across LoRA chunks."""

    def __init__(
        self,
        head: nn.Linear | LoRALinear,
        vocab_size: int,
        softcap: float | None,
        *,
        reuse_pack: bool,
    ) -> None:
        self.head = head
        self.vocab_size = vocab_size
        self.softcap = softcap
        self.reuse_pack = reuse_pack
        self.slot: int | None = None
        self.packed: Tensor | None = None

    def _pack(self, b: Tensor) -> None:
        weight = self.head.weight[: self.vocab_size]
        rank = b.size(1)
        if (
            self.reuse_pack
            and self.packed is not None
            and self.packed.size(1) == weight.size(1) + rank
        ):
            # SFT has already consumed the preceding chunk's VJP. Only the
            # adapter columns change, and padded vocabulary rows stay zero.
            self.packed[: self.vocab_size, weight.size(1) :].copy_(b.detach())
            return
        # Align the BF16 logit adjoint to 16 bytes for cuBLAS.
        padding = -self.vocab_size % 8
        parts = weight, b.detach().bfloat16()
        if padding:
            self.packed = weight.new_empty(
                (self.vocab_size + padding, weight.size(1) + rank)
            )
            torch.cat(parts, dim=1, out=self.packed[: self.vocab_size])
            self.packed[self.vocab_size :].zero_()
        else:
            self.packed = torch.cat(parts, dim=1)

    def __call__(
        self, rows: Tensor, labels: Tensor, route: AdapterRouting | None
    ) -> Tensor:
        from ..kernels.head import HeadLogprobs

        if isinstance(self.head, LoRALinear):
            slot = route.spans[0][0] if route is not None else 0
            a, b = self.head.adapter_for_slot(slot).active_weights(
                route.weights(0) if route is not None else None
            )
            if a.size(0):
                b = b[: self.vocab_size]
                # cuBLASLt can reject a one-row BF16 product at odd ranks.
                # Keep both the narrow projection and the packed rows aligned.
                if pad := -a.size(0) % 8:
                    a = F.pad(a, (0, 0, 0, pad))
                    b = F.pad(b, (0, pad))
                if slot != self.slot:
                    self._pack(b)
                    self.slot = slot
                inputs = torch.cat((rows, rows @ a.bfloat16().T), dim=1)
                return HeadLogprobs.apply(
                    inputs, b, None, labels, self.softcap, self.packed
                )

        weight, bias = self.head.weight, self.head.bias
        if self.vocab_size < weight.size(0):
            weight = weight[: self.vocab_size]
            if bias is not None:
                bias = bias[: self.vocab_size]
        return HeadLogprobs.apply(rows, weight, bias, labels, self.softcap, None)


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
    routing = current_adapter_routing() if isinstance(lm_head, LoRALinear) else None
    pad_last = target_ids is None and routing is not None
    if pad_last:
        # Every internal document ends in a masked prediction. Keep the same
        # projection shape when that document is last or scored on its own.
        targets = F.pad(targets, (0, 1), value=-100)
    elif target_ids is None:
        hidden = hidden[:, :-1]
    states = hidden.reshape(-1, hidden.size(-1))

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
        # Differentiable scoring can replay chunks in backward. Keep its
        # previously saved weights immutable until the graph is freed.
        project = _HeadProjection(
            lm_head, vocab_size, softcap, reuse_pack=loss_scale is not None
        )
    output = _project_chunks(
        states,
        targets,
        head_chunk_size,
        project,
        routing,
        lm_head,
        loss_scale,
    )
    return output[:, :-1] if pad_last and loss_scale is None else output


def _project_chunks(
    states: Tensor,
    targets: Tensor,
    chunk_size: int,
    project: Callable[[Tensor, Tensor, AdapterRouting | None], Tensor],
    routing: AdapterRouting | None,
    lm_head: nn.Module,
    loss_scale: float | None,
) -> Tensor:
    widths: int | tuple[int, ...] = chunk_size
    routes: Iterator[AdapterRouting | None] = repeat(None)
    if routing is not None:
        chunks = tuple(routing.chunks(chunk_size))
        widths = tuple(chunk.slots.numel() for chunk in chunks)
        routes = iter(chunks)

    if loss_scale is not None:
        params = tuple(p for p in lm_head.parameters() if p.requires_grad)
        if routing is not None and routing.document_weights:
            # Each document owns its gradient leaves. Share the projection
            # and packed vocabulary weight across all documents and chunks.
            lengths = [hi - lo for _, lo, hi in routing.spans]
            losses = []
            for rows, labels, overrides in zip(
                states.split(lengths),
                targets.flatten().split(lengths),
                routing.document_weights,
                strict=True,
            ):
                losses.append(
                    _ChunkedSFTLoss.apply(
                        rows,
                        labels,
                        chunk_size,
                        project,
                        routes,
                        loss_scale,
                        *(overrides.get(p, p) for p in params),
                    )
                )
            return torch.stack(losses).sum()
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
