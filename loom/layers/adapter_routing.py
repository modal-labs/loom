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
from ..kernels.rounding_rng import layer_seed

if TYPE_CHECKING:
    from ..kernels.moe.grouped_linear import DocumentFactors
    from ..kernels.rounding_rng import SeedGenerator
    from .moe_graphs import MoEGraphs


@dataclass(frozen=True, slots=True)
class DocumentRoutes:
    """Inputs to one packed MoE invocation, including its backward graph."""

    factors: DocumentFactors | None
    seed: Tensor | None
    positions: Tensor | None
    capacity: int


@dataclass(frozen=True)
class ExpertDocuments:
    """EP-wide document numbers and local token positions shared by all layers."""

    sources: tuple[tuple[tuple[int, int], ...], ...]
    order: tuple[int, ...]
    slots: Tensor
    token_documents: Tensor
    weights: tuple[Mapping[Tensor, Tensor], ...] = ()
    positions: Tensor | None = None
    contiguous_positions: Tensor | None = None
    seed: Tensor | None = None

    def routes(
        self, factors: DocumentFactors | None, layer_index: int
    ) -> DocumentRoutes:
        seed = layer_seed(self.seed, layer_index) if self.seed is not None else None
        return DocumentRoutes(factors, seed, self.positions, self.slots.numel())

    @classmethod
    def prepare(
        cls,
        routing: AdapterRouting,
        group: dist.ProcessGroup | None,
        context_group: dist.ProcessGroup | None,
        adapters: int,
        *,
        rounding_rng: SeedGenerator | None = None,
        sr_seed: int | None = None,
    ) -> ExpertDocuments:
        cp = context_group.size() if context_group is not None else 1
        docs = tuple((slot, stop - start) for slot, start, stop in routing.spans)
        sources = (docs,)
        start = 0
        if group is not None and cp % group.size():
            # Independent data sources need a common numbering. The source
            # sends the layer seed with the route, so exchange only geometry.
            size = routing.slots.new_tensor(len(docs), dtype=torch.int64)
            dist.all_reduce(size, op=dist.ReduceOp.MAX, group=group)
            local = size.new_zeros((int(size), 2))
            local[: len(docs)] = local.new_tensor(docs)
            gathered = local.new_empty((group.size(), *local.shape))
            dist.all_gather_single(gathered.flatten(0, 1), local, group=group)
            layouts = {}
            ranks = dist.get_process_group_ranks(group)
            for rank, rows in zip(ranks, gathered.tolist(), strict=True):
                layouts.setdefault(
                    rank // cp, tuple((slot, width) for slot, width in rows if width)
                )
            sources = tuple(layouts.values())
            start = sum(
                len(s) for s in sources[: list(layouts).index(dist.get_rank() // cp)]
            )

        # Stable sort by adapter. Each source's documents stay in input order
        # and the grouped projections can share one matrix per adapter.
        all_slots = [s for source in sources for s, _ in source]
        order = tuple(sorted(range(len(all_slots)), key=all_slots.__getitem__))
        inverse = [0] * len(order)
        for i, doc in enumerate(order):
            inverse[doc] = i
        # Leave an empty segment for the CUDA graph's padded token rows.
        capacity = 1 + max(4, 1 << (len(order) - 1).bit_length())
        slots = [all_slots[i] for i in order]
        slots.extend([adapters - 1] * (capacity - len(slots)))
        numbers = inverse[start : start + len(docs)]
        starts = [lo for _, lo, _ in routing.spans]
        metadata = torch.tensor(
            [*slots, *numbers, *starts], dtype=torch.int64, device="cpu"
        ).to(routing.slots.device, non_blocking=True)
        padded, ids, offsets = metadata.split((capacity, len(docs), len(docs)))
        rows = torch.arange(routing.slots.numel(), device=metadata.device)
        segment = torch.searchsorted(offsets, rows, right=True) - 1
        tokens = ids.index_select(0, segment)
        seed = positions = contiguous = None
        if not torch.is_grad_enabled():
            rounding_rng = None
        if rounding_rng is not None:
            if sr_seed is None:
                draw = rounding_rng.reserve(4)
                seed = (
                    draw.seed.view(torch.int64) + draw.block_offset.view(torch.int64)
                ).reshape(1)
            else:
                seed = (
                    torch.tensor([sr_seed], dtype=torch.uint64, device="cpu")
                    .view(torch.int64)
                    .to(rows.device, non_blocking=True)
                )
            if context_group is not None:
                dist.broadcast(seed, group=context_group, group_src=0)
            positions = rows - offsets.index_select(0, segment)
            if cp > 1:
                assert context_group is not None
                cp_rank = context_group.rank()
                # Undo the document-relative zigzag. Rank r holds the r-th
                # chunk and its mirror at the other end of each document.
                halves = offsets.diff(append=offsets.new_tensor([rows.numel()])) // 2
                half = halves.index_select(0, segment)
                # Recurrent stacks own adjacent pairs of chunks instead.
                contiguous = positions + (2 * cp_rank) * half
                positions += (
                    torch.where(positions < half, cp_rank, 2 * cp - 2 - cp_rank) * half
                )
        return cls(
            sources,
            order,
            padded,
            tokens,
            positions=positions,
            contiguous_positions=contiguous,
            seed=seed,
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

    def contiguous(self) -> AdapterRouting:
        """Keep the same spans, with rounding keyed by contiguous document rows."""
        experts = self.experts
        if experts is None or experts.contiguous_positions is None:
            return self
        return replace(
            self, experts=replace(experts, positions=experts.contiguous_positions)
        )

    @cached_property
    def ends(self) -> Tensor:
        """Share the active span boundaries across grouped projections."""
        ends = [stop for _, _, stop in self.spans]
        return self.slots.new_tensor(ends, dtype=torch.int32)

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
        """Pack adjacent spans without moving any document's own chunk cuts."""
        spans: list[tuple[int, int, int]] = []
        start = first = 0

        def chunk() -> AdapterRouting:
            return AdapterRouting(
                self.slots[start : start + spans[-1][2]],
                tuple(spans),
                self.document_weights[first : first + len(spans)],
            )

        for index, (slot, lo, hi) in enumerate(self.spans):
            for left in range(lo, hi, width):
                right = min(left + width, hi)
                if spans and right - start > width:
                    yield chunk()
                    start, first = left, index
                    spans.clear()
                spans.append((slot, left - start, right - start))
        if spans:
            yield chunk()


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
        (prior,) = ctx.saved_tensors
        parts = tuple(g for g in (prior, *grads) if g is not None)
        if not parts:
            return None, None, None
        if len(parts) > 2 and parts[0].is_cuda:
            from ..kernels.ordered_sum import ordered_sum

            return ordered_sum(parts), None, None
        return sum(parts[1:], parts[0]), None, None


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
