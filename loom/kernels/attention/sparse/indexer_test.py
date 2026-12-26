from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.engine import _deterministic_training

from . import indexer
from .index_quant import pack_index_keys
from .indexer import _block_scores, _compact, _positions, select_indices


def test_position_order_and_document_offsets() -> None:
    ids = torch.tensor([[1, 0, -1], [7, 5, 6], [-1, -1, -1]], dtype=torch.int32)
    starts = torch.tensor([0, 5, 8], dtype=torch.int32)
    local = _positions(ids, 8, starts)
    assert local.dtype == torch.int32
    assert local.tolist() == [[0, 1, -1], [0, 1, 2], [-1, -1, -1]]


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("width", [1, 259, 2048])
def test_sort_positions(width: int) -> None:
    rows, keys = 17, 4096
    torch.manual_seed(41)
    ids = torch.randint(-512, keys, (rows, width), dtype=torch.int32)
    ids[0] = -1
    ids[ids < 0] = -1
    starts = torch.arange(rows, dtype=torch.int32) * keys
    packed = torch.where(ids < 0, -1, ids + starts[:, None])
    expected = _positions(ids.clone(), keys)
    assert torch.equal(_positions(ids.cuda(), keys).cpu(), expected)
    assert torch.equal(
        _positions(packed.cuda(), keys * rows, starts.cuda()).cpu(), expected
    )


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_long_zero_ties(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    # An explicit 32-head input exercises the regular Selector on identical
    # scores. The narrower input also tests partial chunks and exact recovery
    # for a few rows whose entire visible interval has score zero.
    torch.manual_seed(97)
    rows, keys, heads, prefix = 1031, 131072, 4, 1025
    capacity = indexer._tie_capacity(heads, keys)
    assert 16384 < capacity < keys
    assert indexer._tie_capacity(8, keys) < 16384
    monkeypatch.setattr(indexer, "_CANDIDATE_BYTES", 512 * capacity * 8)
    with torch.device("cuda"):
        q = torch.randn(rows, 32, 128, dtype=torch.bfloat16)
        w = torch.randn(rows, 32)
        q[:, heads:] = 0
        w[:, heads:] = 0
        w[::257] = 0
        w[1::3] = -w[1::3].abs()
        k = torch.randn(keys + prefix, 128, dtype=torch.bfloat16).to(dtype)
        if dtype == torch.float8_e4m3fn:
            k = pack_index_keys(k, torch.ones(len(k)))
        q = q.to(dtype)
    ranges = ((prefix - 3, prefix), (keys - rows + 3, keys))

    def select(h: int) -> Tensor:
        return select_indices(
            q[:, :h], k, w[:, :h], ratio=1, ranges=ranges, key_lengths=(prefix, keys)
        )[0]

    with _deterministic_training():
        expected = select(32)
        actual = select(heads)
        replay = select(heads)
        alone, _ = select_indices(
            q[:3, :heads], k[:prefix], w[:3, :heads], ratio=1, ranges=ranges[:1]
        )
    assert torch.equal(actual, expected)
    assert torch.equal(actual, replay)
    assert torch.equal(actual[:3], alone)
    assert torch.equal(actual[257], torch.arange(512, device="cuda"))


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("heads", [4, 8])
def test_small_indexer_packed_selection(heads: int) -> None:
    # Small integer operands give exact scores and frequent ties. An empty
    # first key prefix and a packed offset exercise compressed CP ranges.
    torch.manual_seed(13)
    q = torch.randint(-1, 2, (9, heads, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.randint(-1, 2, (517, 128), dtype=torch.bfloat16, device="cuda")
    w = torch.randint(-1, 2, (9, heads), dtype=torch.bfloat16, device="cuda")
    with _deterministic_training():
        packed, _ = select_indices(
            q,
            k,
            w,
            ratio=2,
            ranges=((0, 1), (0, 4), (1026, 1030)),
            key_lengths=(0, 2, 515),
        )
        alone, _ = select_indices(q[5:], k[2:], w[5:], ratio=2, ranges=((1026, 1030),))
    assert packed.dtype == torch.int32
    assert packed[:5, :2].tolist() == [[-1, -1], [-1, -1], [0, -1], [0, -1], [0, 1]]
    assert (packed[:5, 2:] == -1).all()
    assert torch.equal(packed[5:], alone)
    scores = ((q[5:].float() @ k[2:].float().T).relu_() * w[5:, :, None]).sum(1)
    limits = torch.tensor([513, 514, 514, 515], device="cuda")
    scores.masked_fill_(torch.arange(515, device="cuda") >= limits[:, None], -torch.inf)
    expected = scores.argsort(descending=True, stable=True)[:, :512].sort().values
    assert torch.equal(alone, expected)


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
    low, high = -torch.inf, torch.finfo(torch.float32).max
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
    # A short prefix and a CP suffix share a pack with candidate pruning.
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
    assert (blocks[:3, 0] == 0).all() and (blocks[:3, 1:] == -1).all()
    filtered, _ = select_indices(
        packed_q,
        packed_k,
        -packed_w,
        ratio=1,
        ranges=((0, 3), (start, start + rows)),
        key_lengths=(3, len(k)),
        candidate_blocks=blocks,
    )
    assert torch.equal(filtered[:3], packed[:3])
    assert torch.equal(filtered[3:], consumer)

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


def _fp8_winner(q: Tensor, k: Tensor, weights: Tensor, scale: Tensor) -> int:
    best, _ = select_indices(
        q.to(torch.float8_e4m3fn).cuda(),
        pack_index_keys(k.to(torch.float8_e4m3fn), scale).cuda(),
        weights.cuda(),
        ratio=1,
        ranges=((1, 2),),
        topk=1,
    )
    return int(best.item())


@pytest.mark.gpu(sm=(100, 103))
def test_fp8_scores_add_32_channels_at_once() -> None:
    q, k = torch.zeros(1, 32, 128), torch.zeros(2, 128)
    # Next to 2**16, FP32 drops each 2**-8 alone but keeps the sum of both.
    q[0, 0, [0, 1, 17]] = k[1, [0, 1, 17]] = torch.tensor([256, 2**-4, 2**-4])
    k[0, 0] = 128
    weights = torch.zeros(1, 32)
    weights[0, 0] = 1
    assert _fp8_winner(q, k, weights, torch.tensor([2.0, 1.0])) == 1


@pytest.mark.gpu(sm_min=90)
def test_fp8_scoring_preserves_fp32_head_weights() -> None:
    q, k = torch.zeros(1, 32, 128), torch.eye(2, 128)
    q[0, :3] = k[[0, 1, 0]]
    # Key 0 scores 1 + 2**-10. Rounding head 1 to BF16 drops key 1's
    # score from 1 + 2**-9 to 1, reversing the ranking.
    weights = torch.zeros(1, 32)
    weights[0, :3] = torch.tensor([1, 1 + 2**-9, 2**-10])
    assert _fp8_winner(q, k, weights, torch.ones(2)) == 1


@pytest.mark.gpu(sm_min=90)
def test_packed_fp8_selection_breaks_ties_by_position() -> None:
    # Equal dot products make scores proportional to the key scales.
    lengths = (3, 1, 129)
    q = torch.ones(5, 32, 128, dtype=torch.float8_e4m3fn)
    k = torch.ones(sum(lengths), 128, dtype=torch.float8_e4m3fn)
    scale = torch.ones(sum(lengths))
    scale[:3] = torch.tensor([1, 2, 2])
    scale[-3:] = torch.tensor([2, 2, 4])
    picked, _ = select_indices(
        q.cuda(),
        pack_index_keys(k, scale).cuda(),
        torch.ones(5, 32, device="cuda"),
        ratio=1,
        ranges=((1, 3), (0, 1), (127, 129)),
        key_lengths=lengths,
        topk=2,
    )
    # As key 128 becomes visible, key 126 wins the tie with key 127.
    assert picked.tolist() == [[0, 1], [1, 2], [0, -1], [126, 127], [126, 128]]


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("blocks", [2, 3])
def test_source_topk_with_pinned_last_block(blocks: int) -> None:
    # Identical strong keys in the first two blocks. The last block is
    # pinned even though it has a lower score. With two block slots, the
    # second token winner must come from outside the candidate list.
    with torch.device("cuda"):
        q = torch.ones(1, 32, 128, dtype=torch.bfloat16)
        k = torch.zeros(15, 128, dtype=torch.bfloat16)
        k[::4] = 1
        k[-3:] = 0
        weights = torch.ones(1, 32, dtype=torch.float32)
    ids, candidates = select_indices(
        q,
        k,
        weights,
        ratio=1,
        ranges=((14, 15),),
        topk=2,
        produce_candidates=True,
        block_size=4,
        topk_blocks=blocks,
    )
    assert ids.tolist() == [[0, 4]]
    assert candidates is not None
    assert candidates.tolist() == [[*range(blocks - 1), 3]]
