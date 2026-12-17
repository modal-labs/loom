"""Logical Philox addresses carried alongside the token routes."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _keys(
    Ids: tl.tensor,
    Seeds: tl.tensor,
    Out: tl.tensor,
    n: tl.tensor,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = route // K
    seed = tl.load(Seeds + 2 * token, route < n, 0)
    position = tl.load(Seeds + 2 * token + 1, route < n, 0)
    expert = tl.load(Ids + route, route < n, 0).to(tl.int64)
    address = (expert << 42) | (position * K + route % K)
    tl.store(Out + 2 * route, seed, route < n)
    tl.store(Out + 2 * route + 1, address, route < n)


def source_route_keys(ids: Tensor, seeds: Tensor) -> Tensor:
    keys = seeds.new_empty((ids.numel(), 2))
    _keys[(triton.cdiv(ids.numel(), 256),)](
        ids.contiguous(), seeds, keys, ids.numel(), ids.size(1), 256
    )
    return keys
