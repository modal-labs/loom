"""Token-to-adapter assignments shared by projections in one model forward."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

if TYPE_CHECKING:
    from .moe_graphs import MoEGraphs


@dataclass(frozen=True)
class AdapterRouting:
    """Rank-local token rows in ascending adapter ID order."""

    slots: Tensor
    spans: tuple[tuple[int, int, int], ...]

    @cached_property
    def ends(self) -> Tensor:
        """Share the active span boundaries across grouped projections."""
        ends = [stop for _, _, stop in self.spans]
        return self.slots.new_tensor(ends, dtype=torch.int32)

    @classmethod
    def from_documents(
        cls, slots: Tensor, widths: tuple[int, ...], adapters: tuple[int, ...]
    ) -> AdapterRouting:
        """Combine sorted documents into one projection span per active adapter."""
        spans: list[tuple[int, int, int]] = []
        start = 0
        for slot, width in zip(adapters, widths, strict=True):
            stop = start + width
            if spans and slot == spans[-1][0]:
                _, start, _ = spans.pop()
            spans.append((slot, start, stop))
            start = stop
        if start != slots.numel():
            raise ValueError("document widths must cover the local token rows")
        return cls(slots.reshape(-1), tuple(spans))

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


@dataclass(frozen=True, slots=True)
class ExpertBatch:
    """EP input geometry, determined before any model-dependent routing."""

    group: dist.ProcessGroup | None
    max_tokens: int
    adapters: tuple[int, ...]
    reserved_rank: int = 0
    replay: MoEGraphs | None = None
    source_lengths: tuple[int, ...] = ()

    @classmethod
    def prepare(
        cls,
        group: dist.ProcessGroup,
        rows: Tensor,
        tokens: int,
        *,
        num_adapters: int = 1,
        same_pack: bool = False,
        exact: bool = False,
    ) -> ExpertBatch:
        # CP shards of the same pack have equal physical lengths. For EP
        # spanning packs, negotiate the maximum once, before the first layer.
        lengths = (tokens,) * group.size() if exact and same_pack else ()
        if same_pack and num_adapters <= 1:
            return cls(group, tokens, (0,), source_lengths=lengths)
        routing = current_adapter_routing()
        slots = {slot for slot, _, _ in routing.spans} if routing is not None else {0}
        mask = (
            [int(slot in slots) for slot in range(num_adapters)]
            if num_adapters > 1
            else []
        )
        sizes = rows.new_tensor([tokens, *mask], dtype=torch.int32)
        if exact and not same_pack:
            # Exact-size graphs must agree on the whole tuple, even if only
            # one rank changes length. Gather it together with the slot masks.
            world = group.size()
            gathered = sizes.new_empty(world, sizes.numel())
            dist.all_gather_single(gathered.flatten(), sizes, group=group)
            used_slots = gathered[:, 1:].amax(0)
            values = torch.cat((gathered[:, 0], used_slots)).tolist()
            lengths, mask = tuple(values[:world]), values[world:]
            maximum = max(lengths)
        else:
            dist.all_reduce(sizes, op=dist.ReduceOp.MAX, group=group)
            maximum, *mask = sizes.tolist()
        active = tuple(i for i, used in enumerate(mask) if used) or (0,)
        return cls(group, maximum, active, source_lengths=lengths)


type _Layout = tuple[AdapterRouting | None, ExpertBatch | None]

_routing: ContextVar[_Layout] = ContextVar("loom_adapter_routing", default=(None, None))


def current_adapter_routing() -> AdapterRouting | None:
    return _routing.get()[0]


def expert_batch(group: dist.ProcessGroup | None) -> ExpertBatch | None:
    batch = _routing.get()[1]
    return batch if batch is not None and batch.group is group else None


@contextmanager
def use_expert_batch(batch: ExpertBatch) -> Generator[None]:
    token = _routing.set((current_adapter_routing(), batch))
    try:
        yield
    finally:
        _routing.reset(token)


@contextmanager
def use_adapter_routing(routing: AdapterRouting | None) -> Generator[None]:
    token = _routing.set((routing, _routing.get()[1]))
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

    routing: _Layout
    index: int

    def __enter__(self) -> None:
        routing, batch = self.routing
        if batch is not None and batch.replay is not None:
            batch = replace(batch, replay=batch.replay.for_recompute(self.index))
        _recompute_tokens.set(
            (*_recompute_tokens.get(), _routing.set((routing, batch)))
        )

    def __exit__(self, *exc_info: object) -> None:
        *previous, token = _recompute_tokens.get()
        _routing.reset(token)
        _recompute_tokens.set(tuple(previous))


def checkpoint_adapter_context() -> tuple[
    AbstractContextManager, AbstractContextManager
]:
    """Capture the current forward's slots for non-reentrant decoder recomputation."""
    routing = _routing.get()
    batch = routing[1]
    index = batch.replay.index if batch is not None and batch.replay is not None else 0
    return nullcontext(), _ReplayRouting(routing, index)
