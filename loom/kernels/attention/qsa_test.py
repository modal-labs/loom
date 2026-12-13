from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .qsa_select import select_groups
from .qsa_sparse import sparse_attention, supports_sparse_attention


@pytest.mark.gpu(sm_min=90)
def test_qsa_group_selection_and_sparse_backward() -> None:
    from .qsa_fa4 import attention

    torch.manual_seed(88)
    nq, nk, budget = 267, 2567, 512
    prefix = nk - nq
    with torch.device("cuda"):
        queries = torch.randn(nq, 4, 128, dtype=torch.bfloat16)
        queries[0].zero_()  # Every complete group ties. Keep the earliest K.
        keys = torch.randn(nk // 4, 128, dtype=torch.bfloat16)
        # The first query channel sees a single outlier, forcing the full
        # threshold search. All other visible groups tie for the remaining IDs.
        queries[1].zero_()
        queries[1, 0, 0] = 1
        keys[:, 0] = 1
        outlier = prefix // 4 - 1
        keys[outlier, 0] = 256
        ids = torch.full((nq, budget), -1, dtype=torch.int32)
        bits = torch.full((nq, (nk + 127) // 128), -1, dtype=torch.int32)
        select_groups(queries, keys, ids, prefix, budget, indices=True)
        select_groups(queries, keys, bits, prefix, budget)
        assert torch.equal(ids[0], torch.arange(budget))
        assert torch.equal(ids[1, : budget - 1], torch.arange(budget - 1))
        assert ids[1, budget - 1] == outlier
        col = torch.arange(nk)
        visible = col[None] <= torch.arange(prefix, nk)[:, None]
        visible &= ((bits[:, col // 128] >> (col // 4 % 32)) & 1).bool()
        assert torch.equal(
            visible.sum(1), budget * 4 + torch.arange(prefix + 1, nk + 1) % 4
        )

        # A CP suffix followed by a short document with an unaligned origin.
        short = 13
        visible = torch.block_diag(
            visible, torch.ones(short, short, dtype=torch.bool).tril()
        )
        ids = F.pad(ids, (0, 0, 0, short), value=-1)
        bits = F.pad(bits, (0, 0, 0, short), value=-1)
        q, k, v = (
            torch.randn(n, h, 256, dtype=torch.bfloat16, requires_grad=True)
            for n, h in ((nq + short, 8), (nk + short, 1), (nk + short, 1))
        )
        dy = torch.randn_like(q)
    ref = F.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        k.float().transpose(0, 1),
        v.float().transpose(0, 1),
        attn_mask=visible,
        enable_gqa=True,
    ).transpose(0, 1)
    expected = torch.autograd.grad(ref, (q, k, v), dy)
    with _deterministic_training():
        if supports_sparse_attention(q[None], k[None], 2048):
            out = sparse_attention(q[None], k[None], v[None], ids, (nk, short))
        else:
            out = attention(q, k, v, ((nq, nk), (short, short)), bits)
        grads = torch.autograd.grad(out, (q, k, v), dy, retain_graph=True)
        for a, b in zip((out, *grads), (ref, *expected), strict=True):
            assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
        repeated = torch.autograd.grad(out, (q, k, v), dy)
        assert all(torch.equal(a, b) for a, b in zip(grads, repeated, strict=True))
