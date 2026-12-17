"""Ordered LoRA gradients for expert peers serving independent data packs."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from itertools import groupby
from types import MappingProxyType

from torch import Tensor

from .adapter_routing import _DocumentWeights


class ExpertGradients:
    """Fold documents within each data source before adding sources in rank order.

    Different sources can change how their documents interleave across backwards.
    Keep the running sums on the expert owner until the adapter is stepped.
    """

    def __init__(self, params: Sequence[Sequence[Tensor]]) -> None:
        self._params = params
        self._sums: dict[Tensor, dict[int, Tensor]] = {}

    def clear(self, slot: int | None = None) -> None:
        banks = self._params if slot is None else (self._params[slot],)
        for bank in banks:
            for p in bank:
                self._sums.pop(p, None)
                p.grad = None

    @contextmanager
    def accumulate(
        self, sources: tuple[tuple[int, ...], ...]
    ) -> Generator[tuple[Mapping[Tensor, Tensor], ...]]:
        """Supply a separate graph edge for each document in source order."""
        weights: list[dict[Tensor, Tensor]] = []
        leaves: dict[Tensor, dict[int, Tensor]] = {}
        for source, slots in enumerate(sources):
            for slot, documents in groupby(slots):
                copies: list[dict[Tensor, Tensor]] = [{} for _ in documents]
                for p in self._params[slot]:
                    if not p.requires_grad:
                        continue
                    # A preexisting gradient precedes the first data source,
                    # even if that source has no documents in this call.
                    sums = self._sums.setdefault(p, {})
                    if not sums and p.grad is not None:
                        sums[0] = p.grad.detach().clone()
                    leaf = p.detach().requires_grad_()
                    leaves.setdefault(p, {})[source] = leaf
                    prior = sums.get(source)
                    views = (
                        (leaf,)
                        if len(copies) == 1 and prior is None
                        else _DocumentWeights.apply(leaf, len(copies), prior)
                    )
                    for entry, view in zip(copies, views, strict=True):
                        entry[p] = view
                weights.extend(copies)

        # Keep FSDP input hooks away from the local parameter views.
        yield tuple(map(MappingProxyType, weights))

        for p, pending in leaves.items():
            sums = self._sums[p]
            for source, leaf in pending.items():
                if leaf.grad is not None:
                    sums[source] = leaf.grad
            if sums:
                # Clipping and normalization mutate p.grad in place.
                ordered = iter(sorted(sums))
                total = sums[next(ordered)].clone()
                for source in ordered:
                    total.add_(sums[source])
                p.grad = total
