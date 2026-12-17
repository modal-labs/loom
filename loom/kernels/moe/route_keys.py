"""Logical Philox addresses carried alongside the token routes."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _keys(
    Seed: tl.tensor,
    Positions: tl.tensor,
    Out: tl.tensor,
    n: tl.tensor,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = route // K
    seed = tl.load(Seed)
    position = tl.load(Positions + token, route < n, 0)
    # Leave 20 low counter bits for the FP8 blocks in each row.
    address = (position.to(tl.int64) * K + route % K) << 20
    tl.store(Out + 2 * route, seed, route < n)
    tl.store(Out + 2 * route + 1, address, route < n)


def source_route_keys(seed: Tensor, positions: Tensor, topk: int) -> Tensor:
    n = positions.numel() * topk
    keys = seed.new_empty((n, 2))
    if n:
        _keys[(triton.cdiv(n, 256),)](seed, positions.contiguous(), keys, n, topk, 256)
    return keys
