"""Local token order for layers with causal state spanning CP ranks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..kernels.attention.cp.exchange import (
    ContextExchange,
    HaloExchange,
    Redistribute,
    context_exchange,
)
from ..kernels.attention.cp.gather import query_regions
from ..multimodal import ImageBatch
from ..parallelism import ContextShard, ContiguousShard
from .adapter_routing import AdapterRouting, current_adapter_routing

if TYPE_CHECKING:
    from ..engine import PackedDocuments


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
class TokenLayout:
    """Rank-local token ownership and global document boundaries.

    A contiguous view also remembers the original attention order and how
    to get back to it. Local execution requires no process group.
    """

    documents: PackedDocuments
    cp: ContextShard | None = None
    original: TokenLayout | None = None
    plan: ContextExchange | None = None

    @classmethod
    def from_rows(cls, x: Tensor) -> TokenLayout:
        """Describe independent rows flattened into a single token stream."""
        from ..engine import PackedDocuments

        return cls(PackedDocuments.from_rows(x))

    @property
    def position_ids(self) -> Tensor:
        return (self.cp or self.documents).position_ids

    def validate(self, x: Tensor) -> None:
        if (
            x.size(0) != 1
            or x.shape[:2] != self.position_ids.shape
            or x.device != self.position_ids.device
        ):
            raise ValueError("Token layout must match the local input row")
        if self.cp is not None and (
            self.cp.widths[self.cp.group.rank()] != x.size(1)
            or self.documents.position_ids.size(1) != self.cp.global_length
            or self.documents.cu_seqlens.device != x.device
        ):
            raise ValueError("Context shard must match the complete document pack")

    def query_regions(
        self,
    ) -> list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]]:
        """Return the visible KV span and document lengths for each local query run."""
        assert self.cp is not None
        return query_regions(
            self.cp.widths,
            self.cp.group.rank(),
            self.cp.sequence_layout,
            self.documents.physical_lengths,
            window=None,
        )

    def history_positions(self) -> Tensor:
        """Preserve clipped positions without reading before a physical document start."""
        if isinstance(self.cp, SegmentedShard):
            rows = _document_rows(
                self.cp.document_widths,
                self.cp.group.size(),
                self.cp.group.rank(),
                self.position_ids.device,
            )
        else:
            start = self.cp.start if self.cp is not None else 0
            rows = torch.arange(
                start,
                start + self.position_ids.size(1),
                device=self.position_ids.device,
            )
        starts = self.documents.cu_seqlens.index_select(
            0, torch.bucketize(rows, self.documents.cu_seqlens[1:], right=True)
        )
        return torch.minimum(self.position_ids, rows - starts)

    def contiguous(self, *, per_document: bool = True) -> TokenLayout:
        """Redistribute once for a recurrent stack, even when it contains attention."""
        if self.cp is None:
            return self
        if isinstance(self.cp, ContiguousShard):
            # The enclosing stack owns the inverse exchange.
            return TokenLayout(self.documents, self.cp) if self.plan else self
        size, rank = self.cp.group.size(), self.cp.group.rank()
        if size == 1:
            return TokenLayout(
                self.documents,
                ContiguousShard(
                    self.cp.group,
                    self.cp.position_ids,
                    self.cp.start,
                    self.cp.global_length,
                    self.cp.sequence_lengths,
                ),
            )
        width = self.cp.global_length // size
        if (
            sum(self.documents.physical_lengths) != self.cp.global_length
            or self.cp.widths != (width,) * size
        ):
            raise ValueError("Zigzag requires equal CP shards covering the full pack")
        plan = context_exchange(
            self.documents.physical_lengths,
            size,
            rank,
            self.cp.position_ids.device,
            per_document=per_document,
        )
        if per_document and len(self.documents.physical_lengths) > 1:
            widths = tuple(n // size for n in self.documents.physical_lengths)
            rows = _document_rows(widths, size, rank, self.cp.position_ids.device)
            local = SegmentedShard(
                self.cp.group,
                self.documents.position_ids.index_select(1, rows),
                rank * widths[0],
                self.cp.global_length,
                self.cp.widths,
                document_widths=widths,
            )
        else:
            start = rank * width
            positions = self.documents.position_ids[:, start : start + width]
            local = ContiguousShard(
                self.cp.group, positions, start, self.cp.global_length, self.cp.widths
            )
        return TokenLayout(self.documents, local, self, plan)

    def attention_input(self, x: Tensor) -> tuple[Tensor, TokenLayout]:
        """Restore attention rows. Both layouts preserve the same adapter spans."""
        return self.restore(x), self.original or self

    def adapter_routing(self) -> AdapterRouting | None:
        """Map sorted adapter spans when a contiguous shard cuts across the pack."""
        routing = current_adapter_routing()
        if (
            routing is None
            or len(routing.spans) < 2
            or self.plan is None
            or self.cp is None
            or isinstance(self.cp, SegmentedShard)
        ):
            return routing
        # Every zigzag rank owns exactly 1 / size of each document.
        # Expand the CPU bounds and clip them to this rank without a device sync.
        size = self.cp.group.size()
        stop = self.cp.start + self.cp.position_ids.size(1)
        spans = tuple(
            (
                slot,
                max(0, lo * size - self.cp.start),
                min(stop, hi * size) - self.cp.start,
            )
            for slot, lo, hi in routing.spans
            if lo * size < stop and self.cp.start < hi * size
        )
        indices = torch.arange(self.cp.start, stop, device=routing.slots.device) // size
        return AdapterRouting(routing.slots.index_select(0, indices), spans)

    def inject(self, hidden: Tensor, images: ImageBatch | None) -> Tensor:
        """Place image rows on their current owners before residual expansion."""
        if images is None:
            return hidden
        if isinstance(self.cp, SegmentedShard):
            rank = self.cp.group.rank()
            rows = _document_rows(
                self.cp.document_widths,
                self.cp.group.size(),
                rank,
                hidden.device,
            )
            return images.shard(rank, rows).inject(hidden, zigzag=True)
        return images.inject(hidden)

    def to_contiguous(self, x: Tensor) -> Tensor:
        return self._move(x, restore=False)

    def restore(self, x: Tensor) -> Tensor:
        return self._move(x, restore=True)

    def _move(self, x: Tensor, *, restore: bool) -> Tensor:
        if self.plan is None:
            return x
        assert self.cp is not None
        # A contiguous shard can contain only frozen adapters. It still
        # owes its peers gradients in the reverse exchange.
        if (
            torch.is_grad_enabled()
            and x.is_floating_point()
            and not x.requires_grad
            and current_adapter_routing() is not None
        ):
            x = x.detach().requires_grad_()
        return Redistribute.apply(x, self.plan, self.cp.group, restore)
