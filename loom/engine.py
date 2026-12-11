"""A PP=1 step runner and its token-normalized causal LM benchmark objective."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence, Sized
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import accumulate
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint


@dataclass
class StepMetrics:
    grad_norm: float
    extra_metrics: dict[str, float] = field(default_factory=dict)


class StepRunner:
    """Miles-compatible local or replicated-DDP runner. The caller owns the objective."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        *,
        forward_fn: Callable[[nn.Module, dict], Tensor],
        measure_phase: Callable[[str], AbstractContextManager] = nullcontext,
    ):
        self.model = model
        self.optimizer = optimizer
        self.forward_fn = forward_fn
        self._measure = measure_phase

    @torch.no_grad()
    def forward_only_step(
        self, batches: Iterable[dict], compute: Callable[[Tensor, dict], dict]
    ) -> list:
        return [compute(self.forward_fn(self.model, batch), batch) for batch in batches]

    def forward_backward_step(
        self,
        batches: Iterable[dict],
        loss_closure: Callable[[Tensor, dict], tuple[Tensor, dict]],
    ) -> list[dict]:
        # A Miles actor may yield a batch from inside a profiler/replay scope.
        # Only defer synchronization when the last batch is known without lookahead.
        size = len(batches) if isinstance(batches, Sized) else 0
        ddp = isinstance(self.model, DistributedDataParallel)
        logs = []
        for i, batch in enumerate(batches):
            with self.model.no_sync() if ddp and i + 1 < size else nullcontext():
                with self._measure("forward"):
                    loss, log = loss_closure(self.forward_fn(self.model, batch), batch)
                with self._measure("backward"):
                    loss.backward()
            logs.append(log)
        return logs

    def zero_grad(self) -> None:
        if self.optimizer is None:
            raise RuntimeError("zero_grad requires an optimizer")
        self.optimizer.zero_grad(set_to_none=True)

    def apply_step(self) -> StepMetrics:
        if self.optimizer is None:
            raise RuntimeError("apply_step requires an optimizer")
        with self._measure("optimizer"):
            grads = [
                p.grad
                for group in self.optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            # Replicated DDP's gradients are already synchronized. Each scalar
            # norm accumulates in at least FP32 without modifying gradient storage.
            norms = []
            for grad in grads:
                if grad.is_sparse:
                    grad = grad.coalesce().values()
                dtype = torch.promote_types(grad.dtype, torch.float32)
                norm = torch.linalg.vector_norm(grad, dtype=dtype)
                norms.append(norm.to(grads[0].device))
            total_norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else None
            self.optimizer.step()
            grad_norm = total_norm.item() if total_norm is not None else 0.0
        return StepMetrics(grad_norm)


@dataclass(frozen=True)
class PackedDocuments:
    """Offsets include right padding within each independent document."""

    physical_lengths: tuple[int, ...]
    position_ids: Tensor
    cu_seqlens: Tensor

    @classmethod
    def from_lengths(cls, lengths, device):
        lengths = tuple(lengths)
        if not lengths or min(lengths) < 2 or sum(lengths) >= 2**31:
            raise ValueError(
                "packed documents require positive int32 offsets and at least two positions each"
            )
        positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths])
        offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
        return cls(lengths, positions.unsqueeze(0).to(device), offsets.to(device))


@dataclass(frozen=True)
class Microbatch:
    """Independent rows or one packed row. The mask selects target IDs."""

    input_ids: Tensor
    loss_mask: Tensor | None = None
    packed: PackedDocuments | None = None

    def __post_init__(self):
        ids = self.input_ids
        if (
            ids.ndim != 2
            or ids.size(0) == 0
            or ids.size(1) < 2
            or ids.dtype != torch.long
        ):
            raise ValueError(
                "input_ids must be int64 [batch, sequence] with B >= 1 and S >= 2"
            )
        mask = self.loss_mask
        if mask is not None and (
            mask.shape != ids.shape
            or mask.device != ids.device
            or mask.dtype != torch.bool
        ):
            raise ValueError(
                "loss_mask must be boolean and match input_ids shape and device"
            )
        if self.packed is not None:
            positions = self.packed.position_ids
            if (
                ids.size(0) != 1
                or positions.shape != ids.shape
                or positions.device != ids.device
            ):
                raise ValueError("packed positions must match the single input row")
            # A document's first ID is never predicted by the preceding document.
            valid = positions.ne(0)
            object.__setattr__(
                self, "loss_mask", valid if mask is None else valid & mask
            )


@dataclass(frozen=True)
class StepResult:
    """Loss and target count are global over DP. All timings are local milliseconds."""

    loss: float
    grad_norm: float
    target_tokens: int
    forward_ms: float
    backward_ms: float
    optimizer_ms: float
    total_ms: float


def chunked_target_logprobs(
    hidden: Tensor, lm_head: nn.Module, input_ids: Tensor, head_chunk_size: int
) -> Tensor:
    """Return differentiable FP32 next-token log probabilities with bounded head workspace."""
    if head_chunk_size <= 0:
        raise ValueError("head_chunk_size must be positive")
    if getattr(lm_head, "loom_head_backend", "eager") == "fused":
        from .kernels.head import frozen_target_logprobs

        return frozen_target_logprobs(hidden, lm_head, input_ids, head_chunk_size)

    targets = input_ids[:, 1:]
    states = hidden[:, :-1].reshape(-1, hidden.size(-1))

    def project(rows, labels):
        return -F.cross_entropy(lm_head(rows).float(), labels, reduction="none")

    # Checkpoint each projection + log-softmax together. Otherwise autograd would
    # retain one vocab-sized tensor for every chunk until the block stack's backward.
    logprobs = []
    for rows, labels in zip(
        states.split(head_chunk_size), targets.reshape(-1).split(head_chunk_size)
    ):
        if torch.is_grad_enabled():
            values = checkpoint(project, rows, labels, use_reentrant=False)
        else:
            values = project(rows, labels)
        logprobs.append(values)
    return torch.cat(logprobs).view_as(targets)


def _loss_sum(output: Tensor, batch: dict, head_chunk_size: int) -> Tensor:
    ids = batch["input_ids"]
    targets = ids[:, 1:]
    if head_chunk_size:
        if output.shape != targets.shape:
            raise ValueError(
                "chunked model must return next-token log probabilities [B, S-1]"
            )
        losses = -output
    else:
        logits = output
        if logits.ndim != 3 or logits.shape[:2] != ids.shape:
            raise ValueError("model must return logits [B, S, vocab]")
        predictions = logits[:, :-1].reshape(-1, logits.size(-1)).float()
        losses = F.cross_entropy(
            predictions, targets.reshape(-1), reduction="none"
        ).view_as(targets)
    if batch["loss_mask"] is not None:
        losses = losses.masked_fill(~batch["loss_mask"][:, 1:], 0)
    return losses.sum()


class _Clock:
    """CUDA event intervals on the training stream, or wall time on CPU."""

    def __init__(self, device):
        self.intervals = defaultdict(list)
        self.stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )

    def mark(self):
        if self.stream is None:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def sync(self):
        if self.stream is not None:
            self.stream.synchronize()

    @contextmanager
    def measure(self, phase):
        start = self.mark()
        yield
        self.intervals[phase].append((start, self.mark()))

    @contextmanager
    def trace(self, phase):
        with torch.profiler.record_function(f"loom.{phase}"), self.measure(phase):
            yield

    def elapsed_ms(self, phase):
        intervals = self.intervals[phase]
        if self.stream is None:
            return sum((end - start) * 1000 for start, end in intervals)
        return sum(start.elapsed_time(end) for start, end in intervals)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: Sequence[Microbatch],
    *,
    head_chunk_size: int = 0,
    trace_phases: bool = False,
    phase_observer: Callable[[str], AbstractContextManager] | None = None,
) -> StepResult:
    """Accumulate one gradient per valid target and take one optimizer step.

    All DDP ranks must enter the step with the same positive number of
    microbatches. Counts and sequence lengths may differ, including zero
    selected targets on some ranks. Inputs must already be on the model device.
    A positive head_chunk_size selects the model's chunked log-probability path.
    """
    if len(microbatches) == 0:
        raise ValueError("a step requires at least one microbatch")
    if head_chunk_size < 0:
        raise ValueError("head_chunk_size must be nonnegative")
    device = microbatches[0].input_ids.device
    if any(batch.input_ids.device != device for batch in microbatches):
        raise ValueError("all microbatches must be on the same device")
    ddp = isinstance(model, DistributedDataParallel)
    group = model.process_group if ddp else None
    world_size = dist.get_world_size(group) if ddp else 1
    clock = _Clock(device)
    clock.sync()  # Exclude prior work such as input preparation.
    start = perf_counter()
    count = sum(
        batch.loss_mask[:, 1:].sum()
        if batch.loss_mask is not None
        else batch.input_ids[:, 1:].numel()
        for batch in microbatches
    )
    if ddp:
        count = torch.as_tensor(count, dtype=torch.int64, device=device)
        dist.all_reduce(count, group=group)
    target_tokens = int(count)
    if target_tokens == 0:
        raise ValueError(
            "an optimizer step needs at least one selected next-token target"
        )

    # DDP averages rank gradients. Scaling the local sums by world size gives
    # each target equal weight across the complete optimizer batch.
    scale = world_size / target_tokens

    def forward(module, batch):
        kwargs = {"head_chunk_size": head_chunk_size} if head_chunk_size else {}
        if batch["packed"] is not None:
            kwargs["packed"] = batch["packed"]
        return module(batch["input_ids"], **kwargs)

    def loss_closure(output, batch):
        loss_sum = _loss_sum(output, batch, head_chunk_size)
        return loss_sum * scale, {"loss_sum": loss_sum.detach()}

    timer = clock.trace if trace_phases else clock.measure
    if phase_observer is not None:

        @contextmanager
        def measure(phase):
            with timer(phase), phase_observer(phase):
                yield
    else:
        measure = timer

    runner = StepRunner(
        model,
        optimizer,
        forward_fn=forward,
        measure_phase=measure,
    )
    batches = [
        {"input_ids": b.input_ids, "loss_mask": b.loss_mask, "packed": b.packed}
        for b in microbatches
    ]
    runner.zero_grad()
    logs = runner.forward_backward_step(batches, loss_closure)
    metrics = runner.apply_step()
    clock.sync()
    total_ms = (perf_counter() - start) * 1000
    # Metric-only collectives and host logging belong outside the step timing.
    loss_total = torch.stack([log["loss_sum"] for log in logs]).sum()
    if ddp:
        dist.all_reduce(loss_total, group=group)
    return StepResult(
        loss=loss_total.item() / target_tokens,
        grad_norm=metrics.grad_norm,
        target_tokens=target_tokens,
        forward_ms=clock.elapsed_ms("forward"),
        backward_ms=clock.elapsed_ms("backward"),
        optimizer_ms=clock.elapsed_ms("optimizer"),
        total_ms=total_ms,
    )
