"""One outstanding adapter snapshot per trainer. Only disk I/O runs in a worker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from .checkpoint import _finish_snapshot, _stage_snapshot
from .optimizer import Optimizer


def _persist(ready: torch.cuda.Event | None, write: Callable[[], None]) -> None:
    if ready is not None:
        ready.synchronize()
    write()


class AdapterSave:
    """A pending adapter export. Call wait() on every training rank in order."""

    def __init__(
        self,
        device: torch.device,
        slot: int,
        ready: torch.cuda.Event | None,
        job: Future[None] | None,
    ) -> None:
        self._device = device
        self._slot = slot
        self._ready = ready
        self._job = job
        self._done = False
        self._failed = False

    def wait(self) -> None:
        """Finish publication and report any writer failure on every rank."""
        if self._failed:
            raise RuntimeError("This adapter save already failed")
        if not self._done:
            job, self._job = self._job, None
            complete = self._ready.synchronize if self._ready is not None else None
            try:
                _finish_snapshot(
                    self._device, job.result if job is not None else complete
                )
            except BaseException:
                # Do not retain the failed writer's traceback and its CPU snapshot.
                self._failed = True
                raise
            finally:
                self._done = True
                self._ready = None


class AdapterWriter:
    """Serialize writes while the next forward and backward run independently."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self._stream: torch.cuda.Stream | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loom-save")
        self._pending: AdapterSave | None = None

    def save(
        self,
        directory: str | Path,
        *,
        slot: int,
        optimizer: Optimizer | None = None,
    ) -> AdapterSave:
        self.flush()
        device = next(self._model.parameters()).device
        if device.type == "cuda" and self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        try:
            write = _stage_snapshot(
                self._model,
                directory,
                slot,
                optimizer,
                collective=dist.is_initialized(),
                stream=self._stream,
            )
        except BaseException:
            if self._stream is not None:
                self._stream.synchronize()
            raise
        ready = self._stream.record_event() if self._stream is not None else None
        job = self._pool.submit(_persist, ready, write) if write is not None else None
        self._pending = AdapterSave(device, slot, ready, job)
        return self._pending

    def fence(self, slots: Sequence[int]) -> None:
        """Wait for GPU reads of a slot before modifying it. Disk I/O can continue."""
        pending = self._pending
        if (
            pending is not None
            and pending._slot in slots
            and pending._ready is not None
        ):
            torch.cuda.current_stream(pending._device).wait_event(pending._ready)

    def flush(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and not pending._done:
            pending.wait()

    def close(self, *, failed: bool) -> None:
        try:
            # A rank may be lost. Never enter another collective on failure.
            if not failed:
                self.flush()
        finally:
            self._pool.shutdown(wait=True)
