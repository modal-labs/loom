from __future__ import annotations

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .index_quant import pack_index_keys
from .indexer import _block_scores, _compact, rotate_hadamard, select_indices


@pytest.mark.gpu(sm_min=90)
def test_rotary_hadamard_matches_fp32_butterflies() -> None:
    torch.manual_seed(109)
    x = torch.randn(71, 32, 128, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(71, 32, device="cuda")
    c, s = phase.cos(), phase.sin()
    table = torch.stack((c, s), -1).flatten(1)
    for rows in (x, x[:, :1]):
        pairs = rows[..., :64].float().unflatten(-1, (32, 2))
        a, b = pairs.unbind(-1)
        real = a * c[:, None] - b * s[:, None]
        imag = a * s[:, None] + b * c[:, None]
        z = torch.cat((real, imag, rows[..., 64:]), -1).bfloat16().float()
        for stage in range(7):
            u, v = z.unflatten(-1, (-1, 2, 2**stage)).unbind(-2)
            z = torch.stack((u + v, u - v), -2).reshape_as(z)
        expected = (z * 128**-0.5).bfloat16()
        assert torch.equal(rotate_hadamard(rows, table), expected)


def test_candidate_blocks_and_short_cp_prefix() -> None:
    # Reaching the next token completes a compressed key at ratio two.
    q = torch.empty(4, 32, 128)
    positions, blocks = select_indices(
        q, torch.empty(51, 128), torch.empty(4, 32), ratio=2, ranges=((1, 5),), topk=3
    )
    assert positions.tolist() == [[0, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, -1]]
    assert blocks is None

    # One row only sees a prefix. The other's last block must survive even
    # though every older block has a higher maximum.
    low, high = -torch.inf, torch.inf
    scores = torch.tensor([[2, low, low, low, low], [4, 9, 5, 6, 1]])
    maxima = _block_scores(scores, torch.tensor([1, 5]), 2)
    assert maxima.tolist() == [[high, low, low], [9, 6, high]]
    ids = torch.tensor([[0, -1], [0, 2]], dtype=torch.int32)
    compact, lengths = _compact(scores, torch.tensor([1, 5]), ids, 2)
    assert lengths.tolist() == [1, 3]
    assert compact[1].tolist() == [4, 9, 1, low]


@pytest.mark.gpu(sm_min=90)
def test_two_level_index_selection() -> None:
    torch.manual_seed(109)
    start, rows = 18000, 17

    def draw(*shape: int) -> Tensor:
        # Small integers keep reference scores exact, including ties.
        return torch.randint(-3, 4, shape, device="cuda", dtype=torch.bfloat16)

    q, k, weights = draw(rows, 32, 128), draw(start + rows, 128), draw(rows, 32)
    with _deterministic_training():
        source, candidates = select_indices(
            q,
            k,
            weights,
            ratio=1,
            ranges=((start, start + rows),),
            produce_candidates=True,
        )
        consumer, _ = select_indices(
            q,
            k,
            -weights,
            ratio=1,
            ranges=((start, start + rows),),
            candidate_blocks=candidates,
        )
    assert candidates is not None
    # A short prefix and a CP suffix with candidate pruning share a THD launch.
    packed_q, packed_k = torch.cat((q[:3], q)), torch.cat((k[:3], k))
    packed_w = torch.cat((weights[:3], weights))
    packed, blocks = select_indices(
        packed_q,
        packed_k,
        packed_w,
        ratio=1,
        ranges=((0, 3), (start, start + rows)),
        key_lengths=(3, len(k)),
        produce_candidates=True,
    )
    assert blocks is not None and torch.equal(blocks[3:], candidates)
    assert torch.equal(packed[3:], source)
    assert packed[:3, :3].tolist() == [[0, -1, -1], [0, 1, -1], [0, 1, 2]]

    def top(scores: Tensor, count: int) -> Tensor:
        order = scores.argsort(descending=True, stable=True)
        return order[:, :count].sort().values.int()

    scores = ((q.float() @ k.float().T).relu_() * weights.float()[:, :, None]).sum(1)
    lengths = start + torch.arange(1, rows + 1, device="cuda")
    future = torch.arange(k.size(0), device="cuda") >= lengths[:, None]
    causal = scores.masked_fill(future, -torch.inf)
    assert torch.equal(source, top(causal, 512))
    expected = top(_block_scores(causal, lengths, 8), 2048)
    assert torch.equal(candidates, expected)
    keep = torch.zeros(rows, (k.size(0) + 7) // 8, device="cuda", dtype=torch.bool)
    keep.scatter_(1, expected, True)
    keep = keep.repeat_interleave(8, dim=1)[:, : k.size(0)]
    assert torch.equal(
        consumer, top((-scores).masked_fill(future | ~keep, -torch.inf), 512)
    )
    # The shard contains only token 1025, the first to see 513 keys.
    suffix, _ = select_indices(q[:1], k, weights[:1], ratio=2, ranges=((1025, 1026),))
    assert torch.equal(suffix, top(scores[:1, :513], 512))
    # A CP slice can straddle the first row that needs pruning. The
    # final visible key count is 519, requiring a padded score pitch.
    mixed, _ = select_indices(q, k, weights, ratio=2, ranges=((1021, 1021 + rows),))
    valid = (torch.arange(rows, device="cuda") + 1022)[:, None] // 2
    future = torch.arange(519, device="cuda") >= valid
    expected = top(scores[:, :519].masked_fill(future, -torch.inf), 512)
    assert torch.equal(mixed, torch.where(expected < valid, expected, -1))


@pytest.mark.gpu(sm=(100, 103))
def test_fp8_scores_add_32_channels_at_once() -> None:
    q, k = torch.zeros(1, 32, 128), torch.zeros(2, 128)
    # Next to 2**16, FP32 drops each 2**-8 alone but keeps the sum of both.
    q[0, 0, [0, 1, 17]] = k[1, [0, 1, 17]] = torch.tensor([256, 2**-4, 2**-4])
    k[0, 0] = 128
    weights = torch.zeros(1, 32)
    weights[0, 0] = 1
    best, _ = select_indices(
        q.to(torch.float8_e4m3fn).cuda(),
        pack_index_keys(k.to(torch.float8_e4m3fn), torch.tensor([2.0, 1.0])).cuda(),
        weights.cuda(),
        ratio=1,
        ranges=((1, 2),),
        topk=1,
    )
    assert best.tolist() == [[1]]


@pytest.mark.gpu(sm_min=90)
def test_packed_fp8_selection_breaks_ties_by_position() -> None:
    torch.manual_seed(23)
    lengths, ranges = (130, 3, 257), ((0, 130), (1, 3), (200, 257))
    rows = sum(hi - lo for lo, hi in ranges)

    def draw(*shape: int) -> Tensor:
        return torch.randint(-3, 4, shape, device="cuda").float()

    q, k, weights = draw(rows, 32, 128), draw(sum(lengths), 128), draw(rows, 32)
    scale = draw(sum(lengths)).exp2()
    picked, _ = select_indices(
        q.to(torch.float8_e4m3fn),
        pack_index_keys(k.to(torch.float8_e4m3fn), scale),
        weights,
        ratio=1,
        ranges=ranges,
        key_lengths=lengths,
        topk=64,
    )
    queries = [hi - lo for lo, hi in ranges]
    for (lo, hi), n, ids, query, keys, w in zip(
        ranges,
        lengths,
        picked.split(queries),
        q.split(queries),
        (k * scale[:, None]).split(lengths),
        weights.split(queries),
        strict=True,
    ):
        scores = torch.einsum("th,ths->ts", w, (query @ keys.T).relu())
        visible = torch.arange(lo + 1, hi + 1, device="cuda")[:, None]
        future = torch.arange(max(n, 64), device="cuda") >= visible
        scores = F.pad(scores, (0, future.size(1) - n)).masked_fill(future, -torch.inf)
        best = scores.argsort(descending=True, stable=True)[:, :64].sort().values
        assert torch.equal(ids, torch.where(best < visible, best, -1).int())
