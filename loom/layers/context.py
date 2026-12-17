"""Local token order for layers with causal state spanning CP ranks."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..kernels.attention.cp_exchange import (
    ContextExchange,
    Redistribute,
    context_exchange,
)
from ..parallelism import ContextShard, ContiguousShard
from .adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)


@dataclass(frozen=True, kw_only=True)
class SegmentedShard(ContiguousShard):
    """One contiguous context shard per document, concatenated in pack order."""

    parts: tuple[ContiguousShard, ...]


def _segmented_shard(cp: ContextShard) -> SegmentedShard:
    packed = cp.packed
    assert packed is not None
    size, rank = cp.group.size(), cp.group.rank()
    parts = []
    positions = packed.position_ids.split(packed.physical_lengths, dim=1)
    for pos, real in zip(positions, packed.real_lengths, strict=True):
        length = pos.size(1)
        document = replace(
            packed,
            physical_lengths=(length,),
            position_ids=pos,
            real_lengths=(real,),
        )
        width = length // size
        start = rank * width
        parts.append(
            ContiguousShard(
                cp.group,
                pos[:, start : start + width],
                document,
                start,
                length,
                (width,) * size,
            )
        )
    return SegmentedShard(
        cp.group,
        torch.cat([part.position_ids for part in parts], dim=1),
        packed,
        parts[0].start,
        cp.global_length,
        cp.widths,
        parts=tuple(parts),
    )


@dataclass(frozen=True)
class DecoderContext:
    """Keep recurrent stacks contiguous and run attention on the trainer's rows."""

    shard: ContextShard | None
    original: ContextShard | None = None
    plan: ContextExchange | None = None
    routing: AdapterRouting | None = None

    @contextmanager
    def attention_input(
        self, x: Tensor
    ) -> Generator[tuple[Tensor, ContextShard | None]]:
        """Restore token and adapter order together, including on checkpoint replay."""
        if self.plan is None:
            yield x, self.shard
            return
        with use_adapter_routing(self.routing):
            yield self.restore(x), self.original

    def to_contiguous(self, x: Tensor) -> Tensor:
        return self._move(x, restore=False)

    def restore(self, x: Tensor) -> Tensor:
        return self._move(x, restore=True)

    def _move(self, x: Tensor, *, restore: bool) -> Tensor:
        if self.plan is None:
            return x
        assert self.shard is not None
        # A contiguous shard can contain only frozen adapters. It still
        # owes its peers gradients in the reverse exchange.
        if (
            self.routing is not None
            and torch.is_grad_enabled()
            and x.is_floating_point()
            and not x.requires_grad
        ):
            x = x.detach().requires_grad_()
        return Redistribute.apply(x, self.plan, self.shard.group, restore)


@contextmanager
def contiguous_context(
    cp: ContextShard | None, *, per_document: bool = False
) -> Generator[DecoderContext]:
    """Redistribute once for a recurrent stack, even when it contains attention."""
    if cp is None or isinstance(cp, ContiguousShard):
        yield DecoderContext(cp)
        return
    size, rank = cp.group.size(), cp.group.rank()
    if size == 1:
        yield DecoderContext(
            ContiguousShard(
                cp.group,
                cp.position_ids,
                cp.packed,
                cp.start,
                cp.global_length,
                cp.sequence_lengths,
            )
        )
        return
    docs = cp.packed.physical_lengths if cp.packed else (cp.global_length,)
    width = cp.global_length // size
    if sum(docs) != cp.global_length or cp.widths != (width,) * size:
        raise ValueError("Zigzag requires equal CP shards covering the full pack")
    routing = current_adapter_routing()
    if per_document and len(docs) > 1:
        # Each rank still owns the same number of rows in every document,
        # preserving all adapter spans without exchanging the routing IDs.
        plan = context_exchange(
            docs, size, rank, cp.position_ids.device, per_document=True
        )
        yield DecoderContext(_segmented_shard(cp), cp, plan, routing)
        return
    plan = context_exchange(docs, size, rank, cp.position_ids.device)
    start = rank * width
    positions = (
        cp.packed.position_ids[:, start : start + width]
        if cp.packed is not None
        else plan.move(cp.position_ids, cp.group, restore=False)
    )
    local = ContiguousShard(
        cp.group, positions, cp.packed, start, cp.global_length, cp.widths
    )
    layout = DecoderContext(local, cp, plan, routing)
    if routing is None or len(docs) == 1:
        # A plain batch moves columns within each row, so the adapter
        # boundaries and expert schedule also survive rectangular packs.
        yield layout
        return
    ids = layout.to_contiguous(routing.slots.view_as(cp.position_ids)).flatten()
    slots, counts = torch.unique_consecutive(ids, return_counts=True)
    spans = []
    start = 0
    for slot, count in torch.stack((slots, counts), dim=1).tolist():
        spans.append((slot, start, start + count))
        start += count
    with use_adapter_routing(AdapterRouting(ids, tuple(spans))):
        yield layout
