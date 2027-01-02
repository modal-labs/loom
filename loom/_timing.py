"""CPU and CUDA phase timing for training examples and benchmarks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from time import perf_counter
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .train import Trainer


class _Clock:
    """CUDA event intervals on the training stream, or wall time on CPU."""

    def __init__(
        self,
        device: torch.device,
        observer: Callable[[str], AbstractContextManager] | None,
    ) -> None:
        self.intervals = defaultdict(list)
        self.observer = observer or nullcontext
        self.total_ms = 0.0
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

    @contextmanager
    def measure(self, phase: str) -> Generator[None]:
        begin = self.mark()
        with self.observer(phase):
            yield
        self.intervals[phase].append((begin, self.mark()))


@contextmanager
def time_step(
    trainer: Trainer,
    observer: Callable[[str], AbstractContextManager] | None,
) -> Generator[_Clock]:
    clock = _Clock(next(trainer.model.parameters()).device, observer)
    previous, trainer._phase = trainer._phase, clock.measure
    try:
        clock.sync()
        start = perf_counter()
        yield clock
        clock.sync()
        clock.total_ms = (perf_counter() - start) * 1000
    finally:
        trainer._phase = previous
