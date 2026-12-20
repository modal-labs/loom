"""Copy checkpointed inputs on a side stream and prefetch one layer ahead."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from weakref import finalize, ref

import torch
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks

from .host_memory import local_memory


@dataclass
class _Pass:
    previous: ref[_Input] | None = None


_active: ContextVar[_Pass | None] = ContextVar("layer_inputs", default=None)


@contextmanager
def layer_offload_scope() -> Generator[None]:
    """Keep the prefetch chain local to one decoder forward."""
    token = _active.set(_Pass())
    try:
        yield
    finally:
        _active.reset(token)


@cache
def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class _Input:
    def __init__(self, x: Tensor) -> None:
        state = _active.get()
        self.previous = state.previous if state else None
        if state:
            state.previous = ref(self)
        self.device = x.device
        self.restored: Tensor | None = None
        self.owner: torch.cuda.Stream
        self.ready: torch.cuda.Event
        self.wait: finalize

        # Reuse pinned allocations across the different lengths of packed batches.
        capacity = 1 << (x.numel() - 1).bit_length()
        with local_memory(x.device):
            slab = torch.empty(capacity, device="cpu", dtype=x.dtype, pin_memory=True)
        # A different stride can change which tensors a layer saves on replay.
        self.host = slab.as_strided(x.shape, x.stride())

    def prefetch(self) -> None:
        if self.restored is not None:
            return
        self.owner = torch.cuda.current_stream(self.device)
        self.restored = torch.empty_like(self.host, device=self.device)
        stream = _copy_stream(self.device)
        stream.wait_stream(self.owner)
        with torch.cuda.stream(stream):
            self.restored.copy_(self.host, non_blocking=True)
            self.ready = stream.record_event()
        # Partial backward may skip this layer. Fence the allocation before
        # its owner can reuse it, even if unpack never runs.
        self.wait = finalize(self, self.owner.wait_event, self.ready)
        self.wait.atexit = False

    def load(self) -> Tensor:
        self.prefetch()
        assert self.restored is not None
        out, self.restored = self.restored, None
        self.wait()
        consumer = torch.cuda.current_stream(self.device)
        if consumer != self.owner:
            consumer.wait_event(self.ready)
            out.record_stream(consumer)
        if self.previous and (previous := self.previous()) is not None:
            previous.prefetch()
        return out


def _unpack(value: Tensor | _Input) -> Tensor:
    return value.load() if isinstance(value, _Input) else value


@contextmanager
def offload_layer_input(x: Tensor) -> Generator[None]:
    # Overlapping views and slices with holes cannot use a compact slab.
    if (
        not x.is_contiguous()
        and not torch.ops.aten.is_non_overlapping_and_dense.default(x)
    ):
        yield
        return
    saved = _Input(x)
    owner = torch.cuda.current_stream(x.device)
    stream = _copy_stream(x.device)
    stream.wait_stream(owner)
    with torch.cuda.stream(stream):
        saved.host.copy_(x.detach(), non_blocking=True)

    # Checkpoint also saves auxiliary arguments. Only move the hidden state,
    # and avoid retaining its GPU storage through the pack hook.
    target = ref(x)

    def pack(t: Tensor) -> Tensor | _Input:
        return saved if t is target() else t.detach()

    try:
        with saved_tensors_hooks(pack, _unpack):
            yield
    finally:
        # The layer ran while the copy was in flight. Recycle x on its own
        # stream now so the allocator needn't hold the whole decoder's inputs.
        owner.wait_stream(stream)
