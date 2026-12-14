from __future__ import annotations

import pytest
import torch

from .mla_pack import pack_mla_kv


@pytest.mark.gpu(sm_min=90)
def test_mla_pack_and_shared_key_gradient() -> None:
    # Include a non-power-of-two head count and a strided slice of the KV latent.
    kv = torch.randn(
        2, 257, 96, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    extra = torch.randn_like(kv[:, :, :1])[:, :, :, -64:].requires_grad_()
    k, v = kv.split(128, -1)
    expected = (torch.cat((k, extra.expand(-1, -1, 96, -1)), -1), v)
    grads = tuple(
        torch.randn_like(y, memory_format=torch.contiguous_format) for y in expected
    )
    ref = torch.autograd.grad(expected, (kv, extra), grads)
    for save in (False, True):
        result = pack_mla_kv(kv, extra, 128, save_values=save)
        assert result[1].untyped_storage().nbytes() == (v.nbytes if save else kv.nbytes)
        got = torch.autograd.grad(result, (kv, extra), grads)
        torch.testing.assert_close((*result, *got), (*expected, *ref), atol=0, rtol=0)
