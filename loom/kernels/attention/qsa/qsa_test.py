from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .qsa_select import select_groups


@pytest.mark.gpu(sm_min=90)
def test_qsa_group_selection_and_masked_backward() -> None:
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
        bits = torch.full((nq, (nk + 127) // 128), -1, dtype=torch.int32)
        select_groups(queries, keys, bits, ((nq, nk),), budget)
        # Two indexed prefixes with different offsets and an unaligned short
        # neighbor must share the same launch and keep their own mask bits.
        packed = torch.full((nq * 2 + 13, bits.size(1)), -1, dtype=torch.int32)
        select_groups(
            torch.cat((queries, queries[:13], queries)),
            torch.cat((keys, keys[:3], keys)),
            packed,
            ((nq, nk), (13, 13), (nq, nk)),
            budget,
        )
        assert torch.equal(bits, packed[:nq]) and torch.equal(bits, packed[-nq:])
        assert packed[nq:-nq].eq(-1).all()
        col = torch.arange(nk)
        visible = col[None] <= torch.arange(prefix, nk)[:, None]
        visible &= ((bits[:, col // 128] >> (col // 4 % 32)) & 1).bool()
        assert torch.equal(
            visible.sum(1), budget * 4 + torch.arange(prefix + 1, nk + 1) % 4
        )

        assert visible[0, : budget * 4].all()
        assert visible[1, : (budget - 1) * 4].all()
        assert visible[1, 4 * outlier : 4 * outlier + 4].all()

        # A CP suffix followed by a short document with an unaligned origin.
        short = 13
        visible = torch.block_diag(
            visible, torch.ones(short, short, dtype=torch.bool).tril()
        )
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
        out = attention(q, k, v, ((nq, nk), (short, short)), bits)
        grads = torch.autograd.grad(out, (q, k, v), dy, retain_graph=True)
        for a, b in zip((out, *grads), (ref, *expected), strict=True):
            assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
        repeated = torch.autograd.grad(out, (q, k, v), dy)
        first = attention(q[:nq], k[:nk], v[:nk], ((nq, nk),), bits[:nq])
        last = attention(q[nq:], k[nk:], v[nk:], ((short, short),), None)
        torch.testing.assert_close(torch.cat((first, last)), out, rtol=0, atol=0)
        assert all(torch.equal(a, b) for a, b in zip(grads, repeated, strict=True))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("suffix", [4096, 4113])
def test_sparse_qsa_suffix(suffix: int) -> None:
    from .qsa_fa4 import attention
    from .qsa_sparse import sparse_offsets_fit

    # A one-token prefix can push the padded page table past 2**31.
    assert sparse_offsets_fit(((262144, 262144),), 16, 2048)
    assert not sparse_offsets_fit(((370688, 370688),), 16, 2896)

    # Exercise both direct dKV stores and two-chunk reduction on CP suffixes
    # with a partial four-token page. Keep some whole key tiles empty.
    torch.manual_seed(391)
    lengths = ((11, 17), (suffix, 8227), (13, 13))
    nq, nk = map(sum, zip(*lengths, strict=True))
    with torch.device("cuda"):
        q, k, v = (
            torch.randn(n, h, 256, dtype=torch.bfloat16, requires_grad=True)
            for n, h in ((nq, 8), (nk, 1), (nk, 1))
        )
        dy = torch.randn_like(q)
        flags = torch.randint(
            -(2**31), 2**31, (nq, (nk + 127) // 128), dtype=torch.int32
        )
        flags[:, 1::4] = 0
        flags[:, 0] |= 1
        masks = []
        start = 0
        for queries, keys in lengths:
            key = torch.arange(keys)
            words = flags[start : start + queries, key // 128]
            keep = ((words >> (key // 4 % 32)) & 1).bool()
            masks.append(keep & (key <= torch.arange(keys - queries, keys)[:, None]))
            start += queries
        keep = torch.block_diag(*masks)

    ref = F.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        k.float().transpose(0, 1),
        v.float().transpose(0, 1),
        attn_mask=keep,
        enable_gqa=True,
    ).transpose(0, 1)
    expected = torch.autograd.grad(ref, (q, k, v), dy)
    with _deterministic_training():

        def run() -> tuple[torch.Tensor, ...]:
            out = attention(q, k, v, lengths, flags)
            return out, *torch.autograd.grad(out, (q, k, v), dy)

        first = run()
        second = run()
        with torch.no_grad():
            assert torch.equal(first[0], attention(q, k, v, lengths, flags))
        for actual, repeated, target in zip(
            first, second, (ref, *expected), strict=True
        ):
            assert torch.equal(actual.view(torch.uint8), repeated.view(torch.uint8))
            assert (
                actual.float() - target.float()
            ).norm() < 0.01 * target.float().norm()
