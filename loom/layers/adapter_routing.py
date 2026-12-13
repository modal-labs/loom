"""Token-to-adapter assignments shared by projections in one model forward."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AdapterRouting:
    """Rank-local token rows in ascending adapter ID order."""

    slots: Tensor
    spans: tuple[tuple[int, int, int], ...]

    @classmethod
    def from_tokens(
        cls, slots: Tensor, input_ids: Tensor, num_adapters: int
    ) -> AdapterRouting:
        if (
            slots.shape != input_ids.shape
            or slots.device != input_ids.device
            or slots.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "adapter_slots must be integer token IDs matching the input shape and device"
            )
        flat = slots.reshape(-1).contiguous()
        if not flat.numel():
            return cls(flat, ())
        # Validate once at the forward boundary. All layers then use these CPU
        # offsets without sorting indices or synchronizing to inspect slots.
        boundaries = torch.arange(
            num_adapters + 1, dtype=flat.dtype, device=flat.device
        )
        offsets = torch.searchsorted(flat, boundaries)
        decreasing = (flat[1:] < flat[:-1]).any()
        *ends, unsorted = torch.cat((offsets, decreasing.long().view(1))).tolist()
        if unsorted:
            raise ValueError(
                "adapter_slots must be sorted by adapter ID; group whole documents before model forward"
            )
        if ends[0] != 0 or ends[-1] != flat.numel():
            raise ValueError(f"adapter_slots must be in [0, {num_adapters})")
        spans = tuple(
            (slot, start, stop)
            for slot, (start, stop) in enumerate(zip(ends[:-1], ends[1:], strict=True))
            if start < stop
        )
        return cls(flat, spans)

    def without_last_column(self, width: int) -> AdapterRouting:
        """Align sorted slots to next-token outputs when the final column is dropped."""
        slots = self.slots.reshape(-1, width)[:, :-1].reshape(-1)
        # Removing every width-th token shifts each flattened endpoint by the
        # number of row endings before it, including endings exactly at stop.
        spans = []
        for slot, start, stop in self.spans:
            lo, hi = start - start // width, stop - stop // width
            if lo < hi:
                spans.append((slot, lo, hi))
        return AdapterRouting(slots, tuple(spans))

    def chunks(self, width: int) -> Iterator[AdapterRouting]:
        """Clip known slot spans to each head chunk without inspecting device data."""
        for start in range(0, self.slots.numel(), width):
            stop = min(start + width, self.slots.numel())
            spans = tuple(
                (slot, max(lo, start) - start, min(hi, stop) - start)
                for slot, lo, hi in self.spans
                if lo < stop and start < hi
            )
            yield AdapterRouting(self.slots[start:stop], spans)

    def expert_groups(
        self, token_ids: Tensor, ends: Tensor
    ) -> Iterator[tuple[int, slice, Tensor, Tensor]]:
        routed_slots = self.slots.index_select(0, token_ids)
        for slot, lo, hi in self.spans:
            mask = routed_slots == slot
            rows = mask.nonzero().flatten()
            prefix = torch.nn.functional.pad(mask.cumsum(0, dtype=torch.int32), (1, 0))
            yield slot, slice(lo, hi), rows, prefix.index_select(0, ends.long())


_routing: ContextVar[AdapterRouting | None] = ContextVar(
    "loom_adapter_routing", default=None
)


def current_adapter_routing() -> AdapterRouting | None:
    return _routing.get()


@contextmanager
def use_adapter_routing(routing: AdapterRouting | None) -> Generator[None]:
    token = _routing.set(routing)
    try:
        yield
    finally:
        _routing.reset(token)


@contextmanager
def routed_rows(indices: Tensor) -> Generator[None]:
    """Restrict sorted source spans to one expert's increasing token indices."""
    routing = current_adapter_routing()
    if routing is None or len(routing.spans) <= 1:
        yield
        return
    # Both native expert dispatchers enumerate (token, top-k position) with
    # torch.where, so intersecting these ranges preserves adapter order.
    boundaries = indices.new_tensor([stop for _, _, stop in routing.spans[:-1]])
    ends = [
        0,
        *torch.searchsorted(indices.contiguous(), boundaries).tolist(),
        indices.numel(),
    ]
    spans = tuple(
        (slot, start, stop)
        for (slot, _, _), start, stop in zip(
            routing.spans, ends[:-1], ends[1:], strict=True
        )
        if start < stop
    )
    with use_adapter_routing(
        AdapterRouting(routing.slots.index_select(0, indices), spans)
    ):
        yield


_recompute_tokens: ContextVar[tuple[Token, ...]] = ContextVar(
    "loom_recompute_slots", default=()
)


@dataclass(frozen=True)
class _ReplayRouting(AbstractContextManager[None]):
    """A retained autograd graph can enter its recomputation context repeatedly."""

    routing: AdapterRouting | None

    def __enter__(self) -> None:
        _recompute_tokens.set((*_recompute_tokens.get(), _routing.set(self.routing)))

    def __exit__(self, *exc_info: object) -> None:
        *previous, token = _recompute_tokens.get()
        _routing.reset(token)
        _recompute_tokens.set(tuple(previous))


def checkpoint_adapter_context() -> tuple[
    AbstractContextManager, AbstractContextManager
]:
    """Capture the current forward's slots for non-reentrant decoder recomputation."""
    return nullcontext(), _ReplayRouting(current_adapter_routing())
