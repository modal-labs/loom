"""Local token order for layers with causal state spanning CP ranks."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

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
def contiguous_context(cp: ContextShard | None) -> Generator[DecoderContext]:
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
    routing = current_adapter_routing()
    layout = DecoderContext(local, cp, plan, routing)
    if routing is None:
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
