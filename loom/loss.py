"""Custom losses over chunks of predictions and results in input order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn

from . import IGNORE_INDEX
from .engine import Microbatch, _forward_batch
from .layers.head import _HeadLoss, selected_logprobs


@dataclass(frozen=True)
class LossChunk:
    """Predictions for a group of input positions on this GPU.

    Each row of `logits` scores the whole vocabulary. `logprobs` selects the
    tokens in `target_ids`. For N positions, these IDs and scores have shape
    [N] for one target or [N, K] for K candidates. `mask` has the same shape
    and marks the targets to include in the loss.

    With a positive `head_chunk_size`, gradients flow back to the model
    through `logits` and `logprobs`. Extra tensors you pass into the loss,
    such as weights or advantages, are treated as constants.

    Use `gather` to line up your own data with the predictions. This example
    computes weighted cross entropy with one weight per explicit target.

        def weighted_ce(chunk: LossChunk):
            weights = chunk.gather(loss_weights)
            losses = -weights * chunk.logprobs
            return losses.masked_fill(~chunk.mask, 0).sum()

        result = trainer.forward_backward(batch, chunk_loss_fn=weighted_ce)

    For importance sampling, compare the current policy with the one that
    generated the tokens. Here the callback also returns per-target losses.

        def importance_sampling(chunk: LossChunk):
            old = chunk.gather(sampling_logprobs)
            adv = chunk.gather(advantages)
            log_ratio = (chunk.logprobs - old).masked_fill(~chunk.mask, 0)
            losses = -log_ratio.exp() * adv.masked_fill(~chunk.mask, 0)
            return losses.sum(), {"losses": losses}

        result = trainer.forward_backward(batch, chunk_loss_fn=importance_sampling)
        losses = result.metrics["losses"]

    Both examples work with multiple candidates. To compare candidates at
    the same position, index the last dimension, e.g. `chunk.logprobs[:, 0]`.
    """

    logits: Tensor
    logprobs: Tensor
    target_ids: Tensor
    mask: Tensor
    row_indices: Tensor

    def gather(self, values: Tensor) -> Tensor:
        """Select rows from [B, S, ...] data aligned with `Microbatch.input_ids`.

        `row_indices` indexes the flattened input before adapter grouping or
        context parallelism. A padding index of -1 produces a row of zeros.
        """
        rows = self.row_indices
        if values.ndim < 2 or values.device != rows.device:
            raise ValueError("Expected [B, S, ...] values on the input device")
        selected = values.flatten(0, 1).index_select(0, rows.clamp_min(0))
        return selected.masked_fill(
            (rows < 0).view(-1, *([1] * (selected.ndim - 1))), 0
        )


type ChunkLossFn = Callable[[LossChunk], Tensor | tuple[Tensor, dict[str, Tensor]]]


@dataclass(frozen=True)
class MicrobatchResult:
    """Detached outputs of `Trainer.forward` and `Trainer.forward_backward`.

    `loss` is the sum for this microbatch before optimizer normalization.
    `logprobs` matches the shape and order of explicit targets, or [B, S-1]
    for next-token prediction. `metrics` contains any per-position tensors
    returned by a custom loss, with the same first two dimensions.

    Each context-parallel rank receives the full result for its replica.
    Padding and missing next-token predictions at packed document boundaries
    are zero. A false `loss_mask` entry still has a score.
    """

    loss: Tensor
    logprobs: Tensor
    metrics: dict[str, Tensor]


def _run_head(
    model: nn.Module, batch: dict, chunk_size: int, objective: _HeadLoss
) -> tuple[Tensor, Tensor]:
    """Return the loss for backward and the original sum for reporting."""
    scale = objective.scale
    if chunk_size and getattr(model, "supports_chunked_sft", False):
        loss = _forward_batch(model, batch, chunk_size, objective)
        if loss.ndim:
            raise ValueError("A model accepting head_loss must return a scalar")
        return loss, loss.detach() if scale == 1 else loss.detach() / scale

    # Plain modules can provide full logits or their own chunked scores.
    if chunk_size and objective.needs_logits:
        raise ValueError("This model requires head_chunk_size=0 for chunk_loss_fn")
    output = _forward_batch(model, batch, chunk_size)
    targets = batch["target_ids"]
    if chunk_size:
        if output.shape != targets.shape:
            raise ValueError("chunked model must return one log probability per target")
        values = output.flatten(0, 1)
    else:
        if output.ndim != 3 or output.shape[:2] != batch["input_ids"].shape:
            raise ValueError("model must return logits [B, S, vocab]")
        values = output[:, : targets.size(1)].flatten(0, 1).float()
        if not objective.needs_logits:
            values = selected_logprobs(values, targets.flatten(0, 1))
    total = objective.fn(values, 0)
    return total * scale, total.detach()


def _cross_entropy(scores: Tensor, mask: Tensor | None) -> Tensor:
    return -(scores if mask is None else scores.masked_fill(~mask, 0)).sum()


def _sft_objective(
    model: nn.Module, batch: dict, chunk_size: int, scale: float
) -> tuple[Tensor, Tensor]:
    """Standalone training only needs a scalar and its unnormalized value."""
    valid = batch["target_mask"]
    mask = valid.flatten(0, 1) if valid is not None else None

    def objective(scores: Tensor, start: int) -> Tensor:
        active = mask[start : start + scores.size(0)] if mask is not None else None
        return _cross_entropy(scores, active)

    return _run_head(model, batch, chunk_size, _HeadLoss(objective, scale=scale))


def microbatch_loss(
    model: nn.Module, batch: dict, chunk_size: int, fn: ChunkLossFn | None
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Keep only selected scores and caller metrics between head projections."""
    targets = batch["target_ids"]
    scores = targets.new_empty(targets.shape, dtype=torch.float32)
    metrics: dict[str, Tensor] = {}
    valid = batch["target_mask"]
    mask = valid.flatten(0, 1) if valid is not None else None
    if fn is not None:
        rows = batch["row_indices"]
        if rows is None:
            ids = batch["input_ids"]
            rows = torch.arange(ids.numel(), device=ids.device).view_as(ids)
        rows = rows[:, : targets.size(1)].flatten()
        labels = targets.flatten(0, 1)
        if batch["score_mask"] is not None:
            labels = labels.masked_fill(
                ~batch["score_mask"].flatten(0, 1), IGNORE_INDEX
            )

    def objective(values: Tensor, start: int) -> Tensor:
        section = slice(start, start + values.size(0))
        selected = values if fn is None else selected_logprobs(values, labels[section])
        scores.flatten(0, 1)[section].copy_(selected.detach())
        active = mask[section] if mask is not None else None
        if fn is None:
            return _cross_entropy(selected, active)
        if active is None:
            active = torch.ones_like(selected, dtype=torch.bool)
        result = fn(LossChunk(values, selected, labels[section], active, rows[section]))
        loss, log = result if isinstance(result, tuple) else (result, {})
        if not isinstance(loss, Tensor) or loss.ndim:
            raise ValueError("chunk_loss_fn must return a scalar loss")
        if torch.is_grad_enabled() and not loss.requires_grad:
            raise ValueError(
                "chunk_loss_fn must return a differentiable loss, even for masked rows"
            )
        if start and log.keys() != metrics.keys():
            raise ValueError("Expected the same metric keys in every chunk")
        for key, value in log.items():
            if (
                not isinstance(value, Tensor)
                or not value.ndim
                or value.size(0) != values.size(0)
            ):
                raise ValueError(f"Expected one value per row for chunk metric {key}")
            if value.device != values.device:
                raise ValueError(f"Expected chunk metric {key} on the input device")
            if not start:
                metrics[key] = value.new_empty((*targets.shape[:2], *value.shape[1:]))
            dest = metrics[key].flatten(0, 1)[section]
            if dest.shape != value.shape or dest.dtype != value.dtype:
                raise ValueError(f"Inconsistent shape or dtype for chunk metric {key}")
            # Even a single column view could keep a full logits matrix alive.
            dest.copy_(value.detach())
        return loss

    loss, _ = _run_head(
        model, batch, chunk_size, _HeadLoss(objective, needs_logits=fn is not None)
    )
    if fn is None and batch["score_mask"] is not None:
        scores.masked_fill_(~batch["score_mask"], 0)
    return loss, scores, metrics


def restore_result(
    batch: Microbatch,
    cp: dist.ProcessGroup | None,
    rows: Tensor | None,
    loss: Tensor,
    scores: Tensor,
    metrics: dict[str, Tensor],
) -> MicrobatchResult:
    """Undo CP sharding and adapter grouping after local autograd has finished."""
    loss = loss.detach()
    if cp is not None:
        # Don't modify a scalar the callback may still own.
        loss = loss.clone()
        dist.all_reduce(loss, group=cp)

    def collect(value: Tensor) -> Tensor:
        if cp is None:
            return value
        full = value.new_empty((cp.size() * value.size(0), *value.shape[1:]))
        dist.all_gather_into_tensor(full, value.contiguous(), group=cp)
        return full

    ids = batch.input_ids
    indices = None if rows is None else collect(rows[:, : scores.size(1)].flatten()) + 1

    def restore(value: Tensor) -> Tensor:
        if indices is None:
            return value
        local = value.flatten(0, 1)
        # Only padding can have repeated indices. Discard its scratch row.
        output = local.new_zeros((ids.numel() + 1, *local.shape[1:]))
        output.index_copy_(0, indices, collect(local))
        width = ids.size(1) - int(batch.target_ids is None)
        return output[1:].view(*ids.shape, *local.shape[1:])[:, :width]

    scores = restore(scores)
    metrics = {key: restore(metrics[key]) for key in sorted(metrics)}
    if batch.target_ids is None and batch._score_mask is not None:
        # The last document after sorting has no final prediction. Give
        # every other document boundary the same value, in any order.
        missing = ~batch._score_mask[:, 1:]
        for value in metrics.values():
            value.masked_fill_(
                missing.view(*missing.shape, *([1] * (value.ndim - 2))), 0
            )
    return MicrobatchResult(loss, scores, metrics)
