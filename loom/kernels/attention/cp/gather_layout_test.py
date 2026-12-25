from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.kernels.attention.cp.gather import (
    _document_indices,
    arrange_kv,
    pack_kv,
    pack_kv_grads,
    query_regions,
)
from loom.parallelism import ContextLayout


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("lengths", "layout", "spans"),
    [
        ((7, 11, 5), ContextLayout.CONTIGUOUS, ((3, 19),)),
        ((12, 12), ContextLayout.CONTIGUOUS, ((0, 12),)),
        ((12, 12, 12), ContextLayout.ZIGZAG, ((0, 6), (0, 36))),
        ((12, 12), ContextLayout.ZIGZAG, ((0, 6), (16, 24))),
    ],
)
def test_kv_collective_layouts_match_reference(
    lengths: tuple[int, ...],
    layout: ContextLayout,
    spans: tuple[tuple[int, int], ...],
) -> None:
    # Noncontiguous inputs, including the dimension consumed by a vector load.
    batch, heads, kd, vd = 3, 2, 16, 19

    def tensors(rows: int, dim: int) -> Tensor:
        raw = torch.randn(
            rows, batch, heads, dim * 2, device="cuda", dtype=torch.bfloat16
        )
        return raw.transpose(0, 1)[..., ::2]

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        inputs = [(tensors(n, kd), tensors(n, vd)) for n in lengths]
        packed = torch.cat([pack_kv(k, v, lengths, False) for k, v in inputs])
        actual = torch.cat([pack_kv(k, v, lengths, True) for k, v in inputs])
        torch.testing.assert_close(actual, packed, rtol=0, atol=0)
        ordered = arrange_kv(packed, lengths, layout)
        grads = tuple(tensors(hi - lo, dim) for lo, hi in spans for dim in (kd, vd))
        if layout == ContextLayout.ZIGZAG:
            from .gather_layout import gather_document_prefixes, pack

            index, adjoint = _document_indices(
                (sum(lengths),), spans, len(lengths), stream
            )
            torch.testing.assert_close(
                gather_document_prefixes(actual, index),
                torch.cat([ordered[lo:hi] for lo, hi in spans]),
                rtol=0,
                atol=0,
            )
            dk, dv = (torch.cat(g, dim=1) for g in (grads[::2], grads[1::2]))
            wire = pack(dk, dv, adjoint.size(0), adjoint=adjoint)
        else:
            torch.testing.assert_close(
                ordered,
                torch.cat([torch.cat((k, v), -1).transpose(0, 1) for k, v in inputs]),
                rtol=0,
                atol=0,
            )
            wire = pack_kv_grads(grads, spans, lengths, layout, True)
        torch.testing.assert_close(
            wire,
            pack_kv_grads(grads, spans, lengths, layout, False),
            rtol=0,
            atol=0,
        )
    stream.synchronize()


def test_single_rank_packed_zigzag_uses_document_causal_regions() -> None:

    assert query_regions((11,), 0, ContextLayout.ZIGZAG, (3, 7, 1), None) == [
        ((0, 11), ((3, 3), (7, 7), (1, 1)))
    ]


@pytest.mark.gpu
@pytest.mark.parametrize(("world", "window"), [(2, None), (4, 5)])
def test_fused_document_prefix_gather_and_adjoint(
    world: int, window: int | None
) -> None:
    from loom.kernels.attention.cp.gather_layout import (
        gather_document_prefixes,
        pack,
    )

    device = torch.device("cuda")
    lengths = (24, 8, 64)
    local = sum(lengths) // world
    shards = (local,) * world
    heads, kd, vd = 2, 9, 13
    full = torch.randn(sum(lengths), 1, heads, kd + vd, device=device)
    positions = torch.arange(sum(lengths), device=device).split(lengths)
    # Independent token ownership built from the physical documents.
    indices = [
        torch.cat(
            [
                part
                for doc in positions
                for part in (
                    doc.chunk(2 * world)[owner],
                    doc.chunk(2 * world)[-1 - owner],
                )
            ]
        )
        for owner in range(world)
    ]
    wire = full[torch.cat(indices)]
    for rank in range(world):
        spans = tuple(
            span
            for span, _ in query_regions(
                shards, rank, ContextLayout.ZIGZAG, lengths, window
            )
        )
        forward, adjoint = _document_indices(
            lengths, spans, world, torch.cuda.current_stream(device)
        )
        reference = torch.cat([full[lo:hi] for lo, hi in spans])
        rows = reference.shape[0]
        actual = gather_document_prefixes(wire, forward)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        grads = tuple(
            torch.randn(1, rows, heads, dim * 2, device=device)[..., ::2]
            for dim in (kd, vd)
        )
        ref_grad = torch.zeros_like(full)
        offset = 0
        for lo, hi in spans:
            n = hi - lo
            for dest, source in zip(
                ref_grad[lo:hi].split((kd, vd), -1), grads, strict=True
            ):
                dest.add_(source[:, offset : offset + n].transpose(0, 1))
            offset += n
        packed_grad = pack(*grads, adjoint.size(0), adjoint=adjoint)
        torch.testing.assert_close(
            packed_grad, ref_grad[torch.cat(indices)], rtol=0, atol=0
        )


@pytest.mark.gpu
def test_document_map_handles_more_than_65535_documents() -> None:
    from loom.kernels.attention.cp.gather_layout import document_indices

    docs = 65536
    ids = torch.arange(docs, dtype=torch.int64, device="cuda")
    metadata = torch.empty((docs, 2, 5), dtype=torch.int64, device=ids.device)
    metadata[:, :, 0] = (4 * ids)[:, None]
    metadata[:, :, 1] = 1
    metadata[:, :, 2] = 0
    metadata[:, 0, 3] = 1
    metadata[:, 1, 3] = 4
    metadata[:, 0, 4] = 5 * ids
    metadata[:, 1, 4] = 5 * ids + 1
    fwd, bwd = document_indices(metadata.flatten(0, 1), 2 * docs, 2, 5 * docs, 4)
    early = 2 * ids
    other = early + 2 * docs
    expected = torch.stack((early, early, other, other + 1, early + 1), dim=1)
    torch.testing.assert_close(fwd, expected.flatten().int(), rtol=0, atol=0)
    torch.testing.assert_close(bwd[early, 0], (5 * ids).int(), rtol=0, atol=0)
    torch.testing.assert_close(bwd[other + 1, 1], (5 * ids + 3).int(), rtol=0, atol=0)
