from __future__ import annotations

import pytest
import torch

from loom.engine import _deterministic_training

from .sparse_mla import sparse_mla


@pytest.mark.gpu(sm_min=90)
def test_sparse_mla_gradients() -> None:
    torch.manual_seed(283)
    n, h, d = 301, 64, 512
    scale = 0.75 * d**-0.5
    with torch.device("cuda"):
        q = torch.randn(n, h, d, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(4096, d, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(q)
        sinks = torch.linspace(-4, 12, h, requires_grad=True)
        # A sliding window and popular keys shared across multiple dKV
        # reduction waves. Top-k is unique within a row except in row 2.
        indices = torch.arange(637, dtype=torch.int32).expand(n, -1).clone()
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
    ref = logits.softmax(-1)[..., :-1] @ keys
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
