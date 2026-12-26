from __future__ import annotations

import pytest
import torch

from loom.engine import _deterministic_training

from . import backward
from .attention import sparse_attention


@pytest.mark.parametrize(
    "heads,dim",
    [
        pytest.param(16, 256, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(32, 256, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(71, 256, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(64, 512, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(33, 512, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(80, 512, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(96, 576, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(129, 576, marks=pytest.mark.gpu(sm=(100, 103))),
    ],
)
def test_grouped_gradients(
    monkeypatch: pytest.MonkeyPatch, heads: int, dim: int
) -> None:
    # Disjoint keys force multiple record passes, while popular keys test
    # accumulation across chunk boundaries and across partial head tiles.
    torch.manual_seed(420)
    monkeypatch.setattr(backward, "_RECORDS", 2048)
    monkeypatch.setattr(backward, "_SLOTS", 8192)
    separate = dim == 256
    t, k = 35, 181
    v = dim if separate else 512
    with torch.device("cuda"):
        q = torch.randn(t, heads, dim, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(
            t * k, 2 * dim if separate else dim, dtype=q.dtype, requires_grad=True
        )
        dy = torch.randn(t, heads, v, dtype=q.dtype)
        ids = torch.arange(t * k, dtype=torch.int32).reshape(t, k)
        ids[:, :16] = torch.arange(16, dtype=torch.int32)
        ids[::3, 16:79] = -1
        ids[0] = -1
        sinks = torch.linspace(-3, 7, heads)
        sinks[::2] = -torch.inf
        sinks.requires_grad_()
    scale = dim**-0.5
    rows = kv[ids.long()].float()
    scores = (q.float() @ rows[..., :dim].mT) * scale
    scores.masked_fill_(ids[:, None] < 0, -torch.inf)
    logits = torch.cat((scores, sinks[None, :, None].expand(t, -1, 1)), -1)
    logits[0] = 0
    prob = logits.softmax(-1)[..., :k].masked_fill(ids[:, None] < 0, 0)
    ref = prob @ (rows[..., dim:] if separate else rows[..., :v])
    expected = torch.autograd.grad(ref, (q, kv, sinks), dy)
    with _deterministic_training():
        actual = sparse_attention(q, kv, ids, sinks, scale, unique=True)
        grads = torch.autograd.grad(actual, (q, kv, sinks), dy, retain_graph=True)
        replay = torch.autograd.grad(actual, (q, kv, sinks), dy)
    assert not actual[0].count_nonzero()
    assert not grads[0][0].count_nonzero()
    for a, b in zip(grads, replay, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    for a, b in zip((actual, *grads), (ref, *expected), strict=True):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()
