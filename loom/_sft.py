"""Standalone supervised fine-tuning loop shared by the example, benchmark and tracing."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel

from .engine import (
    Microbatch,
    _deterministic_training,
    _document_routing,
    _lora_batch,
    _moe_replay,
    _order_step_documents,
    _reduce_and_clip,
    _training_group,
    _validate_inputs,
    prepare_microbatch,
)

if TYPE_CHECKING:
    from .load_balancing import ExpertBalance
    from .train import Trainer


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


def sft_step(trainer: Trainer, microbatches: Sequence[Microbatch]) -> StepResult:
    """Time a standalone optimizer step with a single global token mean."""
    _require_idle(trainer)
    adapters = getattr(trainer.model, "lora_adapters", ())
    if any(c is not None and c.scale != 1 for c in adapters):
        raise ValueError("Adapters with alpha != rank step through Trainer.optim_step")
    try:
        return train_step(
            trainer.model,
            trainer.optimizer,
            microbatches,
            head_chunk_size=trainer.head_chunk_size,
            context_group=trainer.context_group,
            expert_balance=trainer._expert_balance,
        )
    finally:
        # A failed step must not block the next one with its own gradients.
        trainer.zero_grad()


def warmup(trainer: Trainer, microbatches: Sequence[Microbatch]) -> None:
    """Compile a complete SFT step without changing weights, optimizer or RNG state."""
    from .train import temporary_update

    _require_idle(trainer)
    with temporary_update(trainer.model, trainer.optimizer) as scratch:
        train_step(
            trainer.model,
            scratch,
            microbatches,
            head_chunk_size=trainer.head_chunk_size,
            context_group=trainer.context_group,
        )


def _require_idle(trainer: Trainer) -> None:
    if trainer._writer is not None:
        trainer._writer.fence(range(len(trainer._params)))
    pending = any(
        p.grad is not None
        for group in trainer.optimizer.param_groups
        for p in group["params"]
    )
    if trainer._group is not None:
        # An adapter may have gradients on one replica only. Agree before a
        # peer enters the step's collectives.
        status = trainer._counts.new_tensor(pending)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=trainer._group)
        pending = bool(status.item())
    if pending:
        raise RuntimeError(
            "Finish or discard accumulated gradients before a standalone step"
        )


@contextmanager
def _accumulate_gradients(model: nn.Module) -> Generator[None]:
    """Accumulate LoRA locally in microbatch order before the final reduction."""
    if isinstance(model, FSDPModule) and getattr(model, "num_adapters", 0):
        # Deferred reduction keeps the unsharded gradients alive. For full
        # training, reduce-scatter every backward to bound that memory instead.
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        yield


class _Clock:
    """CUDA event intervals on the training stream, or wall time on CPU."""

    def __init__(self, device: torch.device) -> None:
        self.intervals = defaultdict(list)
        self.stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )

    def mark(self) -> float | torch.cuda.Event:
        if self.stream is None:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def sync(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def elapsed_ms(self, phase: str) -> float:
        intervals = self.intervals[phase]
        if self.stream is None:
            return sum((end - start) * 1000 for start, end in intervals)
        return sum(start.elapsed_time(end) for start, end in intervals)


@_deterministic_training()
def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: Sequence[Microbatch],
    *,
    head_chunk_size: int | None = None,
    context_group: dist.ProcessGroup | None = None,
    expert_balance: ExpertBalance | None = None,
    phase_observer: Callable[[str], AbstractContextManager] | None = None,
) -> StepResult:
    """Accumulate one gradient per valid target and take one optimizer step.

    All contributing ranks must enter the step with the same positive number of
    microbatches. Counts and sequence lengths may differ, including zero
    selected targets on some ranks. Inputs must already be on the model device.
    Loom models chunk the vocabulary projection by default. Zero selects full logits.
    CP ranks receive identical logical microbatches within each context group.
    Configure EP and FSDP before training_optimizer, which also registers replicas.
    """
    from .loss import _sft_objective
    from .models.base import Model

    if len(microbatches) == 0:
        raise ValueError("a step requires at least one microbatch")
    if isinstance(model, DistributedDataParallel):
        # Its token counts would stay local while the wrapper averages gradients.
        raise TypeError(
            "Loom reduces replica gradients itself. Give training_optimizer "
            "and train_step the model, not a DistributedDataParallel wrapper"
        )
    if not isinstance(model, Model):
        raise TypeError("train_step requires a loom.models.Model")
    device = microbatches[0].input_ids.device
    if any(batch.input_ids.device != device for batch in microbatches):
        raise ValueError("all microbatches must be on the same device")
    group = _training_group(model)
    if head_chunk_size is None:
        head_chunk_size = model.default_head_chunk_size
    if head_chunk_size < 0:
        raise ValueError("head_chunk_size must be nonnegative")
    world_size = dist.get_world_size(group) if group is not None else 1
    if context_group is not None and dist.get_world_size(context_group) > 1:
        if group is None or not set(
            dist.get_process_group_ranks(context_group)
        ).issubset(dist.get_process_group_ranks(group)):
            raise ValueError(
                "context-parallel training requires a training group covering every context rank"
            )
    microbatches, _ = _order_step_documents(model, microbatches, context_group)
    batches = [
        prepare_microbatch(batch, context_group, pad_token_id=model.pad_token_id)
        for batch in microbatches
    ]
    clock = _Clock(device)
    clock.sync()  # Exclude prior work such as input preparation.
    start = perf_counter()
    counts = _validate_inputs(model, microbatches, group, prepared=batches)
    target_tokens = sum(counts)
    if target_tokens == 0:
        raise ValueError(
            "an optimizer step needs at least one selected next-token target"
        )

    # FSDP and the local reducer both average over the full training group.
    scale = world_size / target_tokens

    @contextmanager
    def measure(phase: str) -> Generator[None]:
        begin = clock.mark()
        with phase_observer(phase) if phase_observer is not None else nullcontext():
            yield
        clock.intervals[phase].append((begin, clock.mark()))

    optimizer.zero_grad(set_to_none=True)
    losses = []
    for i, batch in enumerate(batches):
        last = i + 1 == len(batches)
        routing = _document_routing(model, microbatches[i], batch, context_group)
        with (
            nullcontext() if last else _accumulate_gradients(model),
            _moe_replay(model, microbatches[i].sr_seed),
        ):
            with (
                measure("forward"),
                expert_balance.collect_batch(batch)
                if expert_balance is not None
                else nullcontext(),
            ):
                loss, value = _sft_objective(
                    model, _lora_batch(batch, routing), head_chunk_size, scale
                )
            with measure("backward"):
                loss.backward()
                if expert_balance is not None:
                    expert_balance.accumulate()
        # Release AccumulateGrad before the next forward. The shared expert
        # projections switch streams when crossing the graph size limit.
        del loss
        losses.append(value)
    with measure("optimizer"):
        if 0 in counts:
            from .adapters import parameters_by_slot

            # A zero gradient still advances Adam momentum and weight decay.
            slots = parameters_by_slot(model, optimizer)
            for count, params in zip(counts, slots, strict=True):
                if not count:
                    for p in params:
                        p.grad = None
        parameters = [
            p
            for g in optimizer.param_groups
            for p in g["params"]
            if p.requires_grad or p.grad is not None
        ]
        norm = _reduce_and_clip(model, optimizer, [parameters], {0: 1.0}).get(0)
        grad_norm = norm.item() if norm is not None else 0.0
        if not math.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite gradients in standalone training step")
        update = expert_balance.prepare(group) if expert_balance is not None else None
        optimizer.step()
        if update is not None:
            update.apply()
    clock.sync()
    total_ms = (perf_counter() - start) * 1000
    # Metric-only collectives and host logging belong outside the step timing.
    loss_total = torch.stack(losses).sum()
    if group is not None:
        dist.all_reduce(loss_total, group=group)
    return StepResult(
        loss=loss_total.item() / target_tokens,
        grad_norm=grad_norm,
        target_tokens=target_tokens,
        forward_ms=clock.elapsed_ms("forward"),
        backward_ms=clock.elapsed_ms("backward"),
        optimizer_ms=clock.elapsed_ms("optimizer"),
        total_ms=total_ms,
    )
