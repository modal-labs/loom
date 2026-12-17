from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .sparse_mla import project_heads, sparse_mla


def test_project_heads_preserves_tail_and_token_order() -> None:
    # Both projection matrices are views into a single KV expansion.
    x = torch.randn(19, 3, 16, requires_grad=True)
    w = torch.randn(3, 20, 24, requires_grad=True)
    wk, wv = w.split((12, 8), 1)
    q = project_heads(x, wk)
    assert q.is_contiguous()
    assert torch.equal(q[..., 24:], x[..., 12:])
    out = project_heads(q[..., :24], wv.mT)
    ref_q = torch.einsum("thd,hdk->thk", x[..., :12], wk)
    ref = torch.einsum("thk,hvk->thv", ref_q, wv)
    dy = torch.randn_like(out)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(
        torch.autograd.grad(out, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)
    )


@pytest.mark.parametrize(
    "h,d,context,topk",
    [
        pytest.param(64, 512, 4096, 637, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(96, 576, 32768, 2048, marks=pytest.mark.gpu(sm=(100, 103))),
    ],
)
def test_sparse_mla_gradients(h: int, d: int, context: int, topk: int) -> None:
    torch.manual_seed(283)
    n = 301
    scale = 0.75 * d**-0.5
    with torch.device("cuda"):
        q = torch.randn(n, h, d, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(context, d, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(q[..., :512])
        sinks = torch.linspace(-4, 12, h, requires_grad=True)
        # A sliding window and popular keys shared across multiple dKV
        # reduction waves. Top-k is unique within a row except in row 2.
        indices = torch.arange(topk, dtype=torch.int32).expand(n, -1).clone()
        indices[:, :128] += torch.arange(n, dtype=torch.int32)[:, None]
        indices[:, 128:] += n
        indices[:, 3:29] = -1
        indices[0] = -1
        indices[1, 1:] = -1
        indices[2, 1] = indices[2, 0]

    keys = kv.float()[indices.clamp_min(0)]
    scores = (q.float() @ keys.transpose(1, 2)) * scale
    scores.masked_fill_((indices == -1).unsqueeze(1), -torch.inf)
    logits = torch.cat((scores, sinks[None, :, None].expand(n, h, 1)), dim=-1)
    ref = logits.softmax(-1)[..., :-1] @ keys[..., :512]
    expected = torch.autograd.grad(ref, (q, kv, sinks), dy)
    with _deterministic_training():
        out = sparse_mla(q, kv, indices, sinks, scale)
        grads = torch.autograd.grad(out, (q, kv, sinks), dy, retain_graph=True)
        repeated = torch.autograd.grad(out, (q, kv, sinks), dy)
    assert not out[0].count_nonzero()
    assert not grads[0][0].count_nonzero()
    for a, b in zip((out, *grads), (ref, *expected), strict=True):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
    for a, b in zip(grads, repeated, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.gpu(sm=(100, 103))
def test_sparse_mla_document_relative_dkv() -> None:
    # The same query rows should accumulate into the same dKV planes,
    # including across cuDNN's 128- and 256-query dispatch thresholds.
    torch.manual_seed(347)
    with _deterministic_training(), torch.device("cuda"):
        n, h, d = 138, 64, 576
        queries = torch.randn(n, h, d, dtype=torch.bfloat16)
        keys = torch.randn(n, d, dtype=torch.bfloat16)
        dy = torch.randn(n, h, 512, dtype=torch.bfloat16)
        sinks = torch.full((h,), -torch.inf)

        def run(before: int, prefix_keys: int) -> tuple[torch.Tensor, ...]:
            q = F.pad(queries, (0, 0, 0, 0, before, 0)).requires_grad_()
            kv = F.pad(keys, (0, 0, prefix_keys, 0)).requires_grad_()
            cols = torch.arange(n, dtype=torch.int32)[None]
            indices = torch.where(
                cols <= torch.arange(n)[:, None], cols + prefix_keys, -1
            )
            out = sparse_mla(
                q,
                kv,
                F.pad(indices, (0, 0, before, 0), value=-1),
                sinks,
                d**-0.5,
                query_lengths=(before, n) if before else (n,),
                kv_lengths=(prefix_keys, n) if before else (n,),
            )[before:]
            dq, dkv = torch.autograd.grad(out, (q, kv), dy)
            return out, dq[before:], dkv[prefix_keys:]

        expected = run(0, 0)
        for prefix in ((22, 22), (177, 241), (64, 8192)):
            torch.testing.assert_close(run(*prefix), expected, rtol=0, atol=0)
