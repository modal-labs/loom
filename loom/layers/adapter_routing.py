"""Token-to-adapter assignments shared by projections in one model forward."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import groupby
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from ..kernels.autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from ..kernels.rounding_rng import SeedGenerator
    from .moe_graphs import MoEGraphs


@dataclass(frozen=True)
class ExpertDocuments:
    """Ordered (slot, local width) pairs for each CP group sharing the experts."""

    sources: tuple[tuple[tuple[int, int], ...], ...]
    local: int
    weights: tuple[Mapping[Tensor, Tensor], ...] = ()
    rounding_rng: SeedGenerator | None = None
    document_keys: Tensor | None = None

    def generators(self, layer_index: int) -> tuple[SeedGenerator, ...] | None:
        if self.rounding_rng is None or not torch.is_grad_enabled():
            return None
        assert self.document_keys is not None
        return self.rounding_rng.for_documents(self.document_keys, layer_index)

    @classmethod
    def prepare(
        cls,
        routing: AdapterRouting,
        group: dist.ProcessGroup | None,
        cp: int,
        *,
        rounding_rng: SeedGenerator | None = None,
        document_keys: Tensor | None = None,
    ) -> ExpertDocuments:
        docs = tuple((slot, stop - start) for slot, start, stop in routing.spans)
        if group is None or cp % group.size() == 0:
            # Peers share a pack and each owns equal widths of every document.
            return cls(
                (docs,), 0, rounding_rng=rounding_rng, document_keys=document_keys
            )

        # Carry each source's document keys in the same collective as its
        # expert schedule. Local pack offsets can differ across EP ranks.
        size = routing.slots.new_tensor(len(docs), dtype=torch.int64)
        dist.all_reduce(size, op=dist.ReduceOp.MAX, group=group)
        local = size.new_zeros((int(size), 3))
        local[: len(docs), :2] = local.new_tensor(docs)
        if document_keys is not None:
            local[: len(docs), 2] = document_keys
        gathered = local.new_empty((group.size(), *local.shape))
        dist.all_gather_single(gathered.flatten(0, 1), local, group=group)
        sources = {}
        keys = []
        ranks = dist.get_process_group_ranks(group)
        for i, (rank, rows) in enumerate(
            zip(ranks, gathered[:, :, :2].tolist(), strict=True)
        ):
            if rank // cp not in sources:
                source = tuple((slot, width) for slot, width in rows if width)
                sources[rank // cp] = source
                if document_keys is not None:
                    keys.append(gathered[i, : len(source), 2])
        return cls(
            tuple(sources.values()),
            list(sources).index(dist.get_rank() // cp),
            rounding_rng=rounding_rng,
            document_keys=torch.cat(keys) if keys else None,
        )


@dataclass(frozen=True)
class AdapterRouting:
    """Rank-local token rows in ascending adapter ID order."""

    slots: Tensor
    spans: tuple[tuple[int, int, int], ...]

    # When a slot repeats, each document gets its own edge to the same
    # FP32 weights. These views also survive activation checkpoint replay.
    document_weights: tuple[Mapping[Tensor, Tensor], ...] = ()
    experts: ExpertDocuments | None = None

    def weights(self, index: int) -> Mapping[Tensor, Tensor]:
        return self.document_weights[index] if self.document_weights else {}

    @cached_property
    def ends(self) -> Tensor:
        """Share the active span boundaries across grouped projections."""
        ends = [stop for _, _, stop in self.spans]
        return self.slots.new_tensor(ends, dtype=torch.int32)

    @cached_property
    def sizes(self) -> tuple[Tensor, ...]:
        """One device-side end offset per span for single-group GEMMs."""
        return self.ends.diff(prepend=self.ends.new_zeros(1)).split(1)

    @classmethod
    def from_documents(
        cls, slots: Tensor, widths: tuple[int, ...], adapters: tuple[int, ...]
    ) -> AdapterRouting:
        """The trainer has already validated and sorted the whole documents."""
        start = 0
        spans = []
        for slot, width in zip(adapters, widths, strict=True):
            spans.append((slot, start, start + width))
            start += width
        if start != slots.numel():
            raise ValueError("document widths must cover the local token rows")
        return cls(slots.reshape(-1), tuple(spans))

    @contextmanager
    def accumulate_documents(
        self, params: Sequence[Sequence[Tensor]]
    ) -> Generator[AdapterRouting]:
        """Keep each slot's FP32 additions in order across backward calls.

        Multi-adapter leaves are local until the optimizer step. Only repeated
        slots need separate graph edges. Move any existing gradient into their
        first addition so AccumulateGrad won't add it a second time.
        """
        weights: list[dict[Tensor, Tensor]] = []
        prior = {}
        try:
            for slot, spans in groupby(self.spans, key=lambda span: span[0]):
                count = sum(1 for _ in spans)
                copies: list[dict[Tensor, Tensor]] = [{} for _ in range(count)]
                if count > 1:
                    for p in params[slot]:
                        if not p.requires_grad:
                            continue
                        if p.grad is not None:
                            prior[p] = p.grad
                            p.grad = None
                        views = _DocumentWeights.apply(p, count, prior.get(p))
                        for entry, view in zip(copies, views, strict=True):
                            entry[p] = view
                weights.extend(copies)
            # These are local parameters, not module inputs. Keep them out
            # of FSDP's input hooks, which otherwise couple the head VJPs
            # to every other document's graph through one backward node.
            if any(weights):
                yield replace(
                    self, document_weights=tuple(map(MappingProxyType, weights))
                )
            else:
                yield self
        finally:
            # An unused parameter, or a failure before backward, still owns
            # the accumulated gradients from the preceding microbatches.
            for p, grad in prior.items():
                if p.grad is None:
                    p.grad = grad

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

    def chunks(self, width: int) -> Iterator[AdapterRouting]:
        """Restart head chunks at each span, retaining its document weights."""
        for index, (slot, lo, hi) in enumerate(self.spans):
            for start in range(lo, hi, width):
                stop = min(start + width, hi)
                yield AdapterRouting(
                    self.slots[start:stop],
                    ((slot, 0, stop - start),),
                    self.document_weights[index : index + 1],
                )


class _DocumentWeights(Function):
    """Alias one weight and reduce its adjoints in document order."""

    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor | None],
        weight: Tensor,
        count: int,
        prior: Tensor | None,
    ) -> tuple[Tensor, ...]:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(prior)
        return (weight,) * count

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor | None], *grads: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        (total,) = ctx.saved_tensors
        for grad in grads:
            if grad is not None:
                total = grad if total is None else total + grad
        return total, None, None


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
