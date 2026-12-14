from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.engine import _deterministic_training

from .mla_indexer import _block_scores, _compact, select_indices


def test_candidate_blocks_and_short_cp_prefix() -> None:
    # Reaching the next token completes a compressed key at ratio two.
    q = torch.empty(4, 32, 128)
    positions, blocks = select_indices(
        q, torch.empty(51, 128), torch.empty(4, 32), ratio=2, start=1, topk=3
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
            q, k, weights, ratio=1, start=start, produce_candidates=True
        )
        consumer, _ = select_indices(
            q, k, -weights, ratio=1, start=start, candidate_blocks=candidates
        )
    assert candidates is not None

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
    suffix, _ = select_indices(q[:1], k, weights[:1], ratio=2, start=1025)
    assert torch.equal(suffix, top(scores[:1, :513], 512))
    # A CP slice can straddle the first row that needs pruning. The
    # final visible key count is 519, requiring a padded score pitch.
    mixed, _ = select_indices(q, k, weights, ratio=2, start=1021)
    valid = (torch.arange(rows, device="cuda") + 1022)[:, None] // 2
    future = torch.arange(519, device="cuda") >= valid
    expected = top(scores[:, :519].masked_fill(future, -torch.inf), 512)
    assert torch.equal(mixed, torch.where(expected < valid, expected, -1))
