"""Copy each saved decoder input once and prefetch it during backward."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from weakref import finalize, ref

import torch
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks

from .host_memory import local_memory


def _pinned_slab(size: int, device: torch.device) -> Tensor:
    # Layer inputs vary with document packing. Reuse a bounded set of
    # allocation sizes even above the rounding threshold for optimizer state.
    capacity = 1 << (size - 1).bit_length()
    with local_memory(device):
        slab = torch.empty(capacity, dtype=torch.uint8, pin_memory=True, device="cpu")
    return slab[:size]


@dataclass
class _Pass:
    whole_layer: bool
    previous: ref[_Input] | None = None
    pending: tuple[Tensor, torch.cuda.Stream] | None = None

    def release(self) -> None:
        # Recycle the source on the compute stream one layer later. Merely
        # recording the copy stream can strand a full pass in the allocator
        # when the CPU queues work faster than the GPU executes it.
        if self.pending is not None:
            source, owner = self.pending
            owner.wait_stream(_copy_stream(source.device))
            self.pending = None


_active: ContextVar[_Pass | None] = ContextVar("layer_offload", default=None)


@contextmanager
def offload_layer_inputs(*, whole_layer: bool) -> Generator[None]:
    state = _Pass(whole_layer)
    token = _active.set(state)
    try:
        yield
    finally:
        _active.reset(token)
        state.release()


@lru_cache
def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class _Input:
    def __init__(self, x: Tensor, state: _Pass) -> None:
        self.device = x.device
        self.previous = state.previous
        state.previous = ref(self)
        self.host = _pinned_slab(x.nbytes, x.device).view(x.dtype)
        self.restored: Tensor | None = None
        self.owner: torch.cuda.Stream
        self.ready: torch.cuda.Event
        self.wait: finalize
        state.release()
        source = x.detach().view(-1)
        owner = torch.cuda.current_stream(x.device)
        state.pending = source, owner
        stream = _copy_stream(x.device)
        stream.wait_stream(owner)
        with torch.cuda.stream(stream):
            self.host.copy_(source, non_blocking=True)

    def prefetch(self) -> None:
        if self.restored is None:
            self.owner = torch.cuda.current_stream(self.device)
            self.restored = torch.empty_like(self.host, device=self.device)
            stream = _copy_stream(self.device)
            stream.wait_stream(self.owner)
            with torch.cuda.stream(stream):
                self.restored.copy_(self.host, non_blocking=True)
                self.ready = stream.record_event()
            # A partial backward can skip a prefetched input. In that case
            # fence its allocation before returning it to the owner stream.
            self.wait = finalize(self, self.owner.wait_event, self.ready)
            self.wait.atexit = False

    def load(self) -> Tensor:
        self.prefetch()
        assert self.restored is not None
        consumer = torch.cuda.current_stream(self.device)
        if consumer == self.owner:
            self.wait()
        else:
            consumer.wait_event(self.ready)
            self.restored.record_stream(consumer)
        if self.previous is not None:
            previous = self.previous()
            self.previous = None
            if previous is not None:
                previous.prefetch()
        return self.restored


type _Save = Tensor | tuple[_Input, torch.Size]


def _unpack(saved: _Save) -> Tensor:
    if isinstance(saved, Tensor):
        return saved
    source, shape = saved
    return source.load().view(shape)


def save_layer_input(
    x: Tensor, *, checkpoint: bool = False, keep_input: bool = False
) -> saved_tensors_hooks | nullcontext:
    """Match the input and flattened aliases without retaining their GPU storage."""
    state = _active.get()
    if (
        state is None
        or keep_input
        or state.whole_layer != checkpoint
        or not x.is_cuda
        or not x.is_contiguous()
    ):
        return nullcontext()
    pointer, size, dtype = x.data_ptr(), x.numel(), x.dtype
    source = None

    def pack(t: Tensor) -> _Save:
        nonlocal source
        if (
            t.numel() != size
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.data_ptr() != pointer
        ):
            return t.detach()
        if source is None:
            source = _Input(t, state)
        return source, t.shape

    return saved_tensors_hooks(pack, _unpack)
