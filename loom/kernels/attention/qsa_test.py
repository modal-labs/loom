from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from .qsa_select import select_groups
from .qsa_sparse import sparse_attention


@pytest.mark.gpu(sm=(100, 103))
def test_qsa_group_selection_and_sparse_backward() -> None:
    torch.manual_seed(88)
    nq, nk, budget = 267, 2567, 512
    prefix = nk - nq
    with torch.device("cuda"):
        queries = torch.randn(nq, 4, 128, dtype=torch.bfloat16)
        queries[0].zero_()  # Every complete group ties. Keep the earliest K.
        keys = torch.randn(nk // 4, 128, dtype=torch.bfloat16)
        ids = torch.full((nq, budget + 1), -1, dtype=torch.int32)
        bits = torch.full((nq, (nk + 127) // 128), -1, dtype=torch.int32)
        select_groups(queries, keys, ids, prefix, budget, indices=True)
        select_groups(queries, keys, bits, prefix, budget)
        assert torch.equal(ids[0, 1:], torch.arange(budget))
        col = torch.arange(nk)
        visible = col[None] <= torch.arange(prefix, nk)[:, None]
        visible &= ((bits[:, col // 128] >> (col // 4 % 32)) & 1).bool()
        assert torch.equal(
            visible.sum(1), budget * 4 + torch.arange(prefix + 1, nk + 1) % 4
        )

        q, k, v = (
            torch.randn(n, h, 256, dtype=torch.bfloat16, requires_grad=True)
            for n, h in ((nq, 8), (nk, 1), (nk, 1))
        )
        dy = torch.randn_like(q)
    out = sparse_attention(q, k, v, ids)
    ref = F.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        k.float().transpose(0, 1),
        v.float().transpose(0, 1),
        attn_mask=visible,
        enable_gqa=True,
    ).transpose(0, 1)
    grads = torch.autograd.grad(out, (q, k, v), dy, retain_graph=True)
    expected = torch.autograd.grad(ref, (q, k, v), dy)
    for a, b in zip((out, *grads), (ref, *expected), strict=True):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
    repeated = torch.autograd.grad(out, (q, k, v), dy)
    assert all(torch.equal(a, b) for a, b in zip(grads, repeated, strict=True))
