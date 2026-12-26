from __future__ import annotations

import pytest
import torch

from .select import select_groups


@pytest.mark.gpu(sm_min=90)
def test_qsa_packed_selection() -> None:
    """FlashTopK must select the same causal groups alone and in a large pack."""
    torch.manual_seed(37)
    budget = 512
    # The packed call is large enough for FlashTopK's adaptive pruning.
    # Only a short suffix of the long document needs a reference score matrix.
    lengths = ((385, 2567), (13, 13), (129, 24579), (7, 524289))
    with torch.device("cuda"):
        queries, keys, expected = [], [], []
        for nq, nk in lengths:
            q = torch.randint(-3, 4, (nq, 4, 128), dtype=torch.bfloat16)
            k = torch.randint(-3, 4, (nk // 4, 128), dtype=torch.bfloat16)
            queries.append(q)
            keys.append(k)
            flags = torch.full((nq, (nk + 127) // 128), -1, dtype=torch.int32)
            expected.append(flags)
            if nk // 4 <= budget:
                continue

            q[0].zero_()  # All keys tie.
            # One extra key beats the first K by a single FP32 ulp only
            # with the original head pairing (0 + 2) + (1 + 3).
            q[:, :, :4] = 0
            q[1] = torch.eye(4, 128, dtype=q.dtype)
            k[:, :4] = 0
            k[: budget + 1, 0] = 2**24
            k[budget, 1] = k[budget, 3] = 1
            select_groups(q, k, flags, ((nq, nk),), budget)

            # Small integer inputs give exact dot products even in TF32.
            a, b, c, d = (q.float() @ k.float().T).relu().unbind(1)
            complete = torch.arange(nk - nq + 1, nk + 1) // 4
            scores = (a + c) + (b + d)
            scores.masked_fill_(torch.arange(len(k)) >= complete[:, None], -torch.inf)
            ids = torch.argsort(scores, descending=True, stable=True)[:, :budget]
            groups = torch.arange(len(k) + 1)
            keep = groups == complete[:, None]
            keep.scatter_(1, ids, True)
            actual = (flags[:, groups // 32] >> (groups % 32)) & 1
            assert torch.equal(actual.bool(), keep)

        packed = torch.full(
            (sum(len(q) for q in queries), expected[-1].size(1)), -1, dtype=torch.int32
        )
        select_groups(torch.cat(queries), torch.cat(keys), packed, lengths, budget)
        for flags, rows in zip(
            expected, packed.split([len(q) for q in queries]), strict=True
        ):
            assert torch.equal(flags, rows[:, : flags.size(1)])
