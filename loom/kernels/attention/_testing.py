"""Small dense attention oracle for tests of CP routing and autograd."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch
from torch import Tensor

if TYPE_CHECKING:
    from loom.engine import PackedDocuments


def _reference_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scaling: float,
    sliding_window: int | None,
    sinks: Tensor | None,
    packed: PackedDocuments | None,
    *,
    query_key_lengths: tuple[tuple[int, int], ...] | None = None,
    batch_invariant: bool = False,
) -> Tensor:
    """Match FA4's bottom-right causal mask over independent query/KV pairs."""
    if query_key_lengths is None:
        query_key_lengths = (
            tuple((n, n) for n in packed.physical_lengths)
            if packed is not None
            else ((q.size(1), k.size(1)),)
        )
    q_lengths, k_lengths = zip(*query_key_lengths, strict=True)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    grouped = q.size(2) // k.size(2)
    outputs = []
    for query, keys, values in zip(
        q.split(q_lengths, dim=1),
        k.split(k_lengths, dim=1),
        v.split(k_lengths, dim=1),
        strict=True,
    ):
        query = query.transpose(1, 2).to(dtype)
        keys, values = (
            t.transpose(1, 2).repeat_interleave(grouped, dim=1).to(dtype)
            for t in (keys, values)
        )
        scores = (query @ keys.mT) * scaling
        nq, nk = scores.shape[-2:]
        distance = torch.arange(nk - nq, nk, device=q.device)[:, None] - torch.arange(
            nk, device=q.device
        )
        scores.masked_fill_(distance < 0, -torch.inf)
        if sliding_window is not None:
            scores.masked_fill_(distance >= sliding_window, -torch.inf)
        if sinks is not None:
            sink = sinks.to(dtype).view(1, -1, 1, 1).expand(*scores.shape[:3], 1)
            scores = torch.cat((scores, sink), dim=-1)
        outputs.append((scores.softmax(-1)[..., :nk] @ values).transpose(1, 2))
    return torch.cat(outputs, dim=1).to(q.dtype)


@contextmanager
def reference_attention() -> Generator[None]:
    """Exercise the real CP exchanges with a dense local attention operator."""
    from . import cp_attention

    with patch.object(cp_attention, "fa4_attention", _reference_attention):
        yield
