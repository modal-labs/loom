from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .select import select_groups


@pytest.mark.gpu(sm_min=90)
def test_qsa_group_selection_and_masked_backward() -> None:
    from .attention import qwen_sparse_attn

    torch.manual_seed(88)
    nq, nk, budget = 267, 2567, 512
    prefix = nk - nq
    with torch.device("cuda"):
        queries = torch.randn(nq, 4, 128, dtype=torch.bfloat16)
        queries[0].zero_()  # Every complete group ties. Keep the earliest K.
        keys = torch.randn(nk // 4, 128, dtype=torch.bfloat16)
        # One outlier wins. All other visible groups tie for the remaining IDs.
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
        out = qwen_sparse_attn(q, k, v, ((nq, nk), (short, short)), bits, budget=budget)
        grads = torch.autograd.grad(out, (q, k, v), dy, retain_graph=True)
        for a, b in zip((out, *grads), (ref, *expected), strict=True):
            assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
        repeated = torch.autograd.grad(out, (q, k, v), dy)
        first = qwen_sparse_attn(
            q[:nq], k[:nk], v[:nk], ((nq, nk),), bits[:nq], budget=budget
        )
        last = qwen_sparse_attn(
            q[nq:], k[nk:], v[nk:], ((short, short),), None, budget=budget
        )
        torch.testing.assert_close(torch.cat((first, last)), out, rtol=0, atol=0)
        assert all(torch.equal(a, b) for a, b in zip(grads, repeated, strict=True))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("prefix", [2040, 8185, 32761])
def test_qsa_prefill_matches_single_query(prefix: int) -> None:
    from .attention import qwen_sparse_attn

    torch.manual_seed(42)
    # Cross the selection budget, a mask word and FlashTopK's dense scan limit.
    nq, nk = 16, prefix + 16
    lengths = ((nq, nk),)
    with torch.device("cuda"), _deterministic_training():
        q = torch.randn(nq, 8, 256, dtype=torch.bfloat16)
        k = torch.randn(nk, 1, 256, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        # Exercise rescales inside a physical 64-key tile.
        q[::2] *= 8
        index_q = torch.randn(nq, 4, 128, dtype=torch.bfloat16)
        index_k = torch.randn(nk // 4, 128, dtype=torch.bfloat16)
        flags = torch.full((nq, (nk + 127) // 128), -1, dtype=torch.int32)
        select_groups(index_q, index_k, flags, lengths, 512)
        prefill = qwen_sparse_attn(q, k, v, lengths, flags, budget=512)
        for i in range(nq):
            end = prefix + i + 1
            suffix = ((1, end),)
            mask = None
            if end // 4 > 512:
                mask = flags.new_full((1, (end + 127) // 128), -1)
                select_groups(
                    index_q[i : i + 1], index_k[: end // 4], mask, suffix, 512
                )
                assert torch.equal(mask, flags[i : i + 1, : mask.size(1)])
            single = qwen_sparse_attn(
                q[i : i + 1], k[:end], v[:end], suffix, mask, budget=512
            )
            assert torch.equal(
                prefill[i].view(torch.uint8), single[0].view(torch.uint8)
            )


@pytest.mark.gpu(sm=(100, 103))
def test_qsa_large_kv_offsets() -> None:
    from .attention import qwen_sparse_attn

    # The last 16 keys start at element 2**31. Share K and V to keep
    # the allocation to 4 GiB and select only this final fragment.
    with torch.device("cuda"), _deterministic_training():
        n = 2**22 + 16
        q = torch.randn(16, 16, 256, dtype=torch.bfloat16)
        kv = torch.zeros(n, 2, 256, dtype=torch.bfloat16)
        kv[-16:].normal_()
        flags = torch.zeros(16, (n + 127) // 128, dtype=torch.int32)
        flags[:, -1] = 0b1111
        out = qwen_sparse_attn(q, kv, kv, ((16, n),), flags, budget=4)
        expected = qwen_sparse_attn(q, kv[-16:], kv[-16:], ((16, 16),), None, budget=4)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("suffix", [4096, 4113])
def test_sparse_qsa_suffix(suffix: int) -> None:
    from .attention import qwen_sparse_attn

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
            -(2**31), 2**31, (nq, (nk + 127) // 128 + 1), dtype=torch.int32
        )[:, :-1]
        if suffix == 4113:
            flags = flags.repeat_interleave(2, dim=1)[:, ::2]
        flags[:, 1::4] = 0
        flags[:, 0] |= 1
        flags[-13:] = -1  # Dense when run alone, masked when packed.
        flags[11] = 0  # A fully masked row has zero output and gradients.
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
        budget = max(m for _, m in lengths) // 4

        def run() -> tuple[torch.Tensor, ...]:
            out = qwen_sparse_attn(q, k, v, lengths, flags, budget=budget)
            return out, *torch.autograd.grad(out, (q, k, v), dy)

        first = run()
        second = run()
        # A dense prefix needs only four page slots when run alone.
        dense = (q[-13:], k[-13:], v[-13:])
        out = qwen_sparse_attn(*dense, ((13, 13),), None, budget=budget)
        grads = torch.autograd.grad(out, dense, dy[-13:])
        for packed, alone in zip(first, (out, *grads), strict=True):
            assert torch.equal(packed[-13:], alone)
        with torch.no_grad():
            assert torch.equal(
                first[0], qwen_sparse_attn(q, k, v, lengths, flags, budget=budget)
            )
            # The same document must follow the same path in isolation.
            start = key = 0
            for n, m in lengths:
                mask = flags[start : start + n, : (m + 127) // 128].contiguous()
                alone = qwen_sparse_attn(
                    q[start : start + n],
                    k[key : key + m],
                    v[key : key + m],
                    ((n, m),),
                    None if n == m else mask,
                    budget=budget,
                )
                assert torch.equal(alone, first[0][start : start + n])
                start += n
                key += m
        for actual, repeated, target in zip(
            first, second, (ref, *expected), strict=True
        ):
            assert torch.equal(actual.view(torch.uint8), repeated.view(torch.uint8))
            assert (
                actual.float() - target.float()
            ).norm() < 0.01 * target.float().norm()
