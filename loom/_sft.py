"""Pack a batch of documents and time a supervised fine-tuning step."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from ._timing import time_step
from .batch_order import order_adapter_microbatches
from .engine import Microbatch
from .train import Trainer, temporary_trainer


@dataclass(frozen=True)
class StepResult:
    """Loss and target count are global over all training ranks. Timings are local milliseconds."""

    loss: float
    grad_norm: float
    target_tokens: int
    forward_ms: float
    backward_ms: float
    optimizer_ms: float
    total_ms: float


def order_step_documents(
    trainer: Trainer,
    microbatches: Sequence[Microbatch],
) -> tuple[Sequence[Microbatch], list[tuple[int, ...]] | None]:
    """Repack across microbatches only when multiple adapters share the model."""
    if getattr(trainer.model, "num_adapters", 0) <= 1:
        return microbatches, None
    cp = trainer.context_group.size() if trainer.context_group else 1
    return order_adapter_microbatches(
        microbatches,
        group=trainer.training_group,
        cp_alignment=2 * cp if cp > 1 else 1,
    )


def sft_step(
    trainer: Trainer,
    microbatches: Sequence[Microbatch],
    *,
    phase_observer: Callable[[str], AbstractContextManager] | None = None,
) -> StepResult:
    """Train each adapter on its own target mean and report the overall token mean."""
    cp = trainer.context_group.size() if trainer.context_group else 1
    if cp > 1 and trainer.training_group is None:
        raise ValueError("Context-parallel training requires a training group")
    _require_idle(trainer, microbatches)
    batches, _ = order_step_documents(trainer, microbatches)
    try:
        with time_step(trainer, phase_observer) as timer:
            with _accumulate(trainer):
                losses = [trainer.forward_backward(batch).loss for batch in batches]
            with timer.measure("optimizer"):
                metrics = trainer.optim_step()
    except BaseException:
        trainer.zero_grad()
        raise

    if not metrics.target_tokens:
        raise ValueError(
            "an optimizer step needs at least one selected next-token target"
        )
    if metrics.skipped_slots:
        warnings.warn(
            f"Skipped adapters with nonfinite gradients: {metrics.skipped_slots}",
            RuntimeWarning,
            stacklevel=2,
        )
    # Each context-parallel rank has the full loss for its replica.
    loss = torch.stack(losses).sum()
    if trainer.training_group is not None:
        dist.all_reduce(loss, group=trainer.training_group)
    return StepResult(
        loss=loss.item() / (cp * metrics.target_tokens),
        grad_norm=metrics.grad_norm,
        target_tokens=metrics.target_tokens,
        forward_ms=timer.elapsed_ms("forward"),
        backward_ms=timer.elapsed_ms("backward"),
        optimizer_ms=timer.elapsed_ms("optimizer"),
        total_ms=timer.total_ms,
    )


def warmup(trainer: Trainer, microbatches: Sequence[Microbatch]) -> None:
    """Compile a complete SFT step without changing weights, optimizer or RNG state."""
    _require_idle(trainer, microbatches)
    with temporary_trainer(trainer) as scratch:
        sft_step(scratch, microbatches)


def _any_rank(trainer: Trainer, *flags: bool) -> Sequence[bool]:
    if trainer.training_group is None:
        return flags
    status = torch.tensor(flags, device=next(trainer.model.parameters()).device)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=trainer.training_group)
    return status.tolist()


@contextmanager
def _accumulate(trainer: Trainer) -> Generator[None]:
    # Agree on input rejections before the optimizer collectives. Propagate
    # execution failures immediately as peers may still be inside the model.
    try:
        yield
    except ValueError:
        _any_rank(trainer, True)
        raise
    if _any_rank(trainer, False)[0]:
        raise ValueError("Another replica rejected a microbatch")


def _require_idle(trainer: Trainer, batches: Sequence[Microbatch]) -> None:
    pending = any(
        p.grad is not None
        for group in trainer.optimizer.param_groups
        for p in group["params"]
    )
    empty, pending = _any_rank(trainer, not batches, pending)
    if empty:
        raise ValueError("a step requires at least one microbatch on every rank")
    if pending:
        raise RuntimeError(
            "Finish or discard accumulated gradients before a standalone step"
        )
