from __future__ import annotations

import pytest
import torch

from .host_embedding import host_embedding


@pytest.mark.gpu(sm_min=90)
def test_host_embedding() -> None:
    weight = torch.empty(17, 131, dtype=torch.bfloat16, pin_memory=True).normal_()
    for dtype in (torch.int32, torch.int64):
        info = torch.iinfo(dtype)
        ids = torch.tensor(
            [[16, 3, 3], [0, 6, 10], [info.min, 17, info.max]], dtype=dtype
        )
        expected = weight[ids[:2].long()]
        out = host_embedding(weight, ids.cuda().T)
        assert out.is_contiguous()
        assert torch.equal(out.cpu().transpose(0, 1)[:2], expected)
        assert not out[:, 2].count_nonzero()
        assert host_embedding(weight, ids.cuda()[:0]).shape == (0, 3, 131)
