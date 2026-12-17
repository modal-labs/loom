from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from . import cp_exchange


@pytest.mark.parametrize(
    "cuts",
    [
        ((8, 0, 0, 0), (64, 8, 0, 0)),
        ((64, 64, 64, 8), (128, 64, 128, 40), (256, 256, 256, 232)),
    ],
)
def test_aligned_context_exchange(cuts: tuple[tuple[int, ...], ...]) -> None:
    """Use global token IDs to model both directions of a CP4 all-to-all."""
    lengths = tuple(map(sum, cuts))
    widths = tuple(n // 4 for n in lengths)
    docs = torch.arange(sum(lengths)).split(lengths)
    original = [torch.cat(rows) for rows in zip(*(doc.chunk(4) for doc in docs))]
    parts = [doc.split(sizes) for doc, sizes in zip(docs, cuts, strict=True)]
    aligned = [torch.cat(rows) for rows in zip(*parts)]
    group = MagicMock(spec=dist.ProcessGroup)
    for rank in range(4):
        plan, local = cp_exchange.aligned_context_exchange(
            widths, 4, rank, 64, torch.device("cpu")
        )
        assert local == tuple(sizes[rank] for sizes in cuts)
        for restore in (False, True):
            src, dst = (aligned, original) if restore else (original, aligned)
            send = [src[rank][torch.isin(src[rank], peer)] for peer in dst]
            recv = [dst[rank][torch.isin(dst[rank], peer)] for peer in src]
            with patch.object(
                cp_exchange, "_exchange", return_value=torch.cat(recv)[:, None]
            ) as exchange:
                result = plan.move(src[rank][None], group, restore=restore)
            wire, received, sent, _ = exchange.call_args.args
            assert sent == tuple(map(len, send))
            assert received == tuple(map(len, recv))
            assert torch.equal(wire, torch.cat(send)[:, None])
            assert torch.equal(result, dst[rank][None])
