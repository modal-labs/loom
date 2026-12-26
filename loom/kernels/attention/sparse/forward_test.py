from __future__ import annotations

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from . import triton_forward


@pytest.mark.parametrize(
    "tmem,heads,dim",
    [
        pytest.param(False, 16, 256, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(False, 64, 512, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(False, 96, 576, marks=pytest.mark.gpu(sm_min=90)),
        pytest.param(True, 16, 256, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(True, 32, 256, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(True, 71, 256, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(True, 64, 512, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(True, 73, 512, marks=pytest.mark.gpu(sm=(100, 103))),
        pytest.param(True, 96, 576, marks=pytest.mark.gpu(sm=(100, 103))),
    ],
)
def test_sparse_forward_log_normalizers(tmem: bool, heads: int, dim: int) -> None:
    torch.manual_seed(283)
    separate = dim == 256
    q = torch.randn(5, heads, dim, dtype=torch.bfloat16)
    kv = torch.randn(149, 2 * dim if separate else dim, dtype=q.dtype)
    ids = torch.arange(137, dtype=torch.int32).expand(len(q), -1).clone()
    ids[0] = -1
    ids[1, :-1] = -1
    ids[2, 1::5] = -1
    ids[3, 1:] = -1
    ids[4, 1] = ids[4, 0]
    scale = dim**-0.5
    rows = kv[ids.clamp_min(0)].double()
    logits = (q.double() @ rows[..., :dim].mT) * scale
    logits.masked_fill_(ids[:, None] < 0, -torch.inf)
    sinks = None
    if not separate or tmem:
        sinks = torch.linspace(-4, 9, heads)
        sinks[::2] = -torch.inf
        logits = torch.cat((logits, sinks[None, :, None].expand(len(q), -1, 1)), -1)
    # Empty rows without a sink have zero output and LSE = log(0).
    weights = logits.softmax(-1)[..., : ids.size(1)].nan_to_num()
    expected = weights @ (rows[..., dim:] if separate else rows[..., :512])
    q, kv, ids = q.cuda(), kv.cuda(), ids.cuda()
    sinks = sinks.cuda() if sinks is not None else None

    def run(query: Tensor, indices: Tensor) -> tuple[Tensor, Tensor]:
        if tmem:
            from . import sm100_forward

            assert sinks is not None
            return sm100_forward.forward_lse(query, kv, indices, sinks, scale)
        return triton_forward.forward_lse(query, kv, indices, sinks, scale)

    out, lse = run(q, ids)
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert not out[0].count_nonzero()
    if sinks is not None:
        assert torch.equal(lse[0], sinks)
    assert (out.cpu().double() - expected).norm() < 0.01 * expected.norm()
    torch.testing.assert_close(
        lse.cpu().double(), logits.logsumexp(-1), atol=2e-5, rtol=2e-5
    )
    # Remove an unrelated query, and round K up to a full tile without
    # changing any positions. Both saved tensors must agree bit for bit.
    padded = F.pad(ids[1:], (0, 55), value=-1)
    actual = run(q[1:], padded)
    for packed, alone in zip((out, lse), actual, strict=True):
        assert torch.equal(packed[1:].view(torch.uint8), alone.view(torch.uint8))
