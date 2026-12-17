"""Local token order for layers with causal state spanning CP ranks."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from ..kernels.attention.cp_exchange import (
    ContextExchange,
    HaloExchange,
    Redistribute,
    context_exchange,
)
from ..multimodal import ImageBatch
from ..parallelism import ContextShard, ContiguousShard
from .adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)


@dataclass(frozen=True, kw_only=True)
class SegmentedShard(ContiguousShard):
    """One contiguous context shard per document, concatenated in pack order."""

    document_widths: tuple[int, ...]


class CausalHistory:
    """Fetch up to `size` preceding rows once for a [B, T, ...] tensor.

    Callers mask delays that cross a document start or a model-specific reset.
    """

    def __init__(
        self, x: Tensor, size: int, cp: ContextShard | None, *, pad: int = 0
    ) -> None:
        self._size = size
        exchange = HaloExchange(cp, size)
        self.values = exchange.prepend(x, pad=pad)
        self._indices = exchange.indices(x.device)

    @property
    def indices(self) -> Tensor:
        """Current rows in the expanded tensor, for kernels that take indices."""
        if self._indices is not None:
            return self._indices
        return torch.arange(self._size, self.values.size(1), device=self.values.device)

    def lag(self, delay: int) -> Tensor:
        """Align a preceding row with each input token, using a view when possible."""
        if not 0 <= delay <= self._size:
            raise ValueError(f"Delay must be between 0 and {self._size} rows")
        if self._indices is not None:
            return self.values.index_select(1, self._indices - delay)
        return self.values.narrow(
            1, self._size - delay, self.values.size(1) - self._size
        )


@lru_cache(maxsize=16)
def _document_rows(
    widths: tuple[int, ...], size: int, rank: int, device: torch.device
) -> Tensor:
    # The document starts advance by size * width in the original pack.
    shift = np.cumsum((0, *widths[:-1])) * (size - 1) + np.array(widths) * rank
    rows = np.arange(sum(widths)) + np.repeat(shift, widths)
    return torch.from_numpy(rows).to(device, non_blocking=True)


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

    def inject(self, hidden: Tensor, images: ImageBatch | None) -> Tensor:
        """Place image rows on their current owners before residual expansion."""
        if images is None:
            return hidden
        if isinstance(shard := self.shard, SegmentedShard):
            rows = _document_rows(
                shard.document_widths,
                shard.group.size(),
                shard.group.rank(),
                hidden.device,
            )
            return images.shard(shard.group.rank(), rows).inject(hidden, zigzag=True)
        return images.inject(hidden)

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
    routing = current_adapter_routing()
    plan = context_exchange(docs, size, rank, cp.position_ids.device)
    if len(docs) > 1:
        packed = cp.packed
        assert packed is not None
        widths = tuple(n // size for n in docs)
        rows = _document_rows(widths, size, rank, cp.position_ids.device)
        local = SegmentedShard(
            cp.group,
            packed.position_ids.index_select(1, rows),
            packed,
            rank * widths[0],
            cp.global_length,
            cp.widths,
            document_widths=widths,
        )
    else:
        start = rank * width
        positions = (
            cp.packed.position_ids[:, start : start + width]
            if cp.packed is not None
            else plan.move(cp.position_ids, cp.group, restore=False)
        )
        local = ContiguousShard(
            cp.group, positions, cp.packed, start, cp.global_length, cp.widths
        )
    # Both layouts keep each adapter’s rows together on every rank.
    yield DecoderContext(local, cp, plan, routing)
