from __future__ import annotations

from types import MappingProxyType

import pytest
import torch
from torch import nn

from .expert_gradients import ExpertGradients


@pytest.mark.parametrize(
    "parts",
    [
        ((2, 3, 1),),
        ((0, 3, 1), (2, 0, 0)),
        ((1, 1, 1), (1, 2, 0)),
        ((1, 0, 0), (0, 2, 1), (1, 1, 0)),
    ],
)
def test_source_order_survives_repacking(parts: tuple[tuple[int, ...], ...]) -> None:
    # Each source has small contributions that would disappear if its
    # documents interleaved with another source's large cancelling terms.
    p = nn.Parameter(torch.ones(1))
    p.grad = torch.tensor([2.0**30])
    grads = [iter((-(2.0**30), 1.0)), iter((2.0**28, -(2.0**28), 2.0)), iter((4.0,))]
    accumulator = ExpertGradients([[p]])
    for counts in parts:
        slots = tuple((0,) * n for n in counts)
        with accumulator.accumulate(slots) as weights:
            values = [
                next(g) for g, n in zip(grads, counts, strict=True) for _ in range(n)
            ]
            terms = []
            for mapping, value in zip(weights, values, strict=True):
                assert isinstance(mapping, MappingProxyType)
                assert mapping[p] is not p and mapping[p].data_ptr() == p.data_ptr()
                terms.append(mapping[p] * value)
            torch.stack(terms).sum().backward()
    assert p.grad is not None and p.grad.item() == 7.0


def test_sources_merge_by_rank_even_if_higher_ranks_arrive_first() -> None:
    p = nn.Parameter(torch.zeros(1))
    accumulator = ExpertGradients([[p]])
    with accumulator.accumulate(((), (), (0,))) as (last,):
        last[p].sum().backward()
    with accumulator.accumulate(((0,), (0,), ())) as (first, second):
        ((first[p] - second[p]) * 2.0**30).backward()
    assert p.grad is not None and p.grad.item() == 1.0


def test_slot_reset_and_independent_source_buffers() -> None:
    a, b, unused = (nn.Parameter(torch.zeros(1)) for _ in range(3))
    frozen = nn.Parameter(torch.zeros(1), requires_grad=False)
    accumulator = ExpertGradients([[a, frozen], [b, unused]])
    with accumulator.accumulate(((0, 1), (1,))) as (first, second, third):
        assert frozen not in first
        (first[a] + 2 * second[b] + 3 * third[b]).backward()
    assert a.grad is not None and a.grad.item() == 1.0
    assert b.grad is not None and b.grad.item() == 5.0
    assert unused.grad is None
    accumulator.clear(0)
    assert a.grad is None
    with accumulator.accumulate(((), (0,))) as (only,):
        (4 * only[a]).backward()
    assert a.grad is not None and a.grad.item() == 4.0
    assert b.grad.item() == 5.0
    # A caller can mutate the published gradient without touching the
    # individual source totals used in the next fold.
    a.grad.zero_()
    with accumulator.accumulate(((1,), (0,))) as (first, second):
        (first[b] + second[a]).backward()
    assert a.grad.item() == 5.0
    assert b.grad.item() == 6.0
    accumulator.clear()
    assert a.grad is None and b.grad is None
    with accumulator.accumulate(((1,), ())) as (only,):
        only[b].sum().backward()
    assert b.grad is not None and b.grad.item() == 1.0
    assert a.grad is None and unused.grad is None
